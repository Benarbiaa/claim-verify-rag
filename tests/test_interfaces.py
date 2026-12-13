"""Stage interfaces: each implementation satisfies its Protocol and does its job.

Fakes everywhere: no network, no model download, no database.
"""

import json

import pytest

from claimverify.answering.decomposition import Decomposer, LLMDecomposer
from claimverify.answering.drafting import Drafter, LLMDrafter
from claimverify.answering.retrieval import HybridRetriever, PgvectorRetriever, RerankingRetriever, Retriever
from claimverify.answering.verification import Judge, LangGraphVerifier, LLMJudge, Verifier
from claimverify.components.embedding import BgeEmbedder, Embedder
from claimverify.contracts import Claim, Document, Draft, Passage, Verdict
from claimverify.indexing.chunking import Chunker, FixedSizeChunker
from claimverify.indexing.loading import FileLoader, Loader
from fakes import WordTokenizer, fake_llm

PASSAGE = Passage(filename="a.pdf", source_type="peer_reviewed_paper", chunk_index=0,
                  text="Evidence.", score=0.9)
VERDICT_JSON = json.dumps({"verdict": "supported", "justification": "a.pdf says so"})


# --- fakes for the stages themselves ------------------------------------------

class FakeEmbedder:
    def embed_texts(self, texts):
        return [[0.0, 1.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


class FakeRetriever:
    def __init__(self):
        self.queries = []

    def retrieve(self, query):
        self.queries.append(query)
        return [PASSAGE]


class FakeJudge:
    def __init__(self):
        self.seen = []

    def judge(self, claim, passages):
        self.seen.append((claim.id, passages))
        return Verdict(claim_id=claim.id, claim=claim.claim, verdict="supported",
                       justification="fake", verifier="fake")


# One document, 5 chunks, in order of meaning (cosine) for any query. Only the 3rd one
# holds the exact terms "faiss" and "400m".
HYBRID_CHUNKS = ["RAG overview.", "RAG models in general.", "The index uses FAISS with 400M entries.",
                 "More about RAG.", "RAG again."]


class FakeConnection:
    """Answers the queries of search_per_document and of the hybrid search, and records
    their parameters."""

    def __init__(self):
        self.params = []

    def cursor(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params=None):
        self.params.append(params)
        if "DISTINCT" in sql:
            self._rows = [("a.pdf",)]
        elif "SELECT filename, chunk_index, text" in sql:          # texts for BM25
            self._rows = [("a.pdf", i, t) for i, t in enumerate(HYBRID_CHUNKS)]
        elif "ORDER BY filename, embedding" in sql:                # full ranking by meaning
            self._rows = [("a.pdf", "peer_reviewed_paper", i, t, 0.9 - i / 10)
                          for i, t in enumerate(HYBRID_CHUNKS)]
        else:                                                       # search_per_document
            self._rows = [("a.pdf", "peer_reviewed_paper", 0, "Evidence.", 0.9)]

    def fetchall(self):
        return self._rows


def claims(n):
    return [Claim(id=f"c{i}", claim=f"claim {i}") for i in range(1, n + 1)]


# --- every implementation satisfies its interface -------------------------------

def test_implementations_satisfy_their_interfaces():
    assert isinstance(FileLoader(), Loader)
    assert isinstance(FixedSizeChunker(WordTokenizer()), Chunker)
    assert isinstance(BgeEmbedder(), Embedder)  # lazy: no model is loaded here
    assert isinstance(PgvectorRetriever(FakeEmbedder(), conn=None), Retriever)
    assert isinstance(HybridRetriever(FakeEmbedder(), conn=None), Retriever)
    assert isinstance(LLMDrafter(fake_llm("x")), Drafter)
    assert isinstance(LLMDecomposer(fake_llm("x")), Decomposer)
    assert isinstance(LLMJudge(fake_llm("x")), Judge)
    assert isinstance(LangGraphVerifier(FakeRetriever(), FakeJudge()), Verifier)


def test_an_object_without_the_method_is_not_a_stage():
    class NotAJudge:
        def evaluate(self, claim, passages): ...

    assert not isinstance(NotAJudge(), Judge)


# --- each implementation does its job --------------------------------------------

def test_file_loader_reads_markdown(tmp_path):
    (tmp_path / "post.md").write_text("Some text.", encoding="utf-8")
    [doc] = FileLoader().load(tmp_path)
    assert (doc.filename, doc.source_type, doc.text) == ("post.md", "blog_post", "Some text.")


def test_fixed_size_chunker_uses_its_settings():
    doc = Document(doc_id="d", filename="a.pdf", source_type="peer_reviewed_paper",
                   text=" ".join(f"w{i}" for i in range(100)))
    chunks = FixedSizeChunker(WordTokenizer(), chunk_size=50, overlap_ratio=0.0).chunk([doc])
    assert [c.tokens for c in chunks] == [50, 50]


def test_pgvector_retriever_searches_with_the_embedders_query_vector():
    conn = FakeConnection()
    passages = PgvectorRetriever(FakeEmbedder(), conn, top_k_per_doc=3).retrieve("question")
    assert passages == [PASSAGE]
    # the per-document query received the embedder's vector and the configured k
    assert conn.params[-1] == ([1.0, 0.0], "a.pdf", [1.0, 0.0], 3)


@pytest.mark.parametrize(("extra_args", "k"), [([], 2), (["--top_k_per_doc", "4"], 4)])
def test_query_check_shows_what_the_drafter_retrieves(monkeypatch, capsys, extra_args, k):
    from claimverify import factory
    from claimverify.answering import query_check

    class ClosableConnection(FakeConnection):
        def close(self):
            pass

    conn = ClosableConnection()
    monkeypatch.setattr(query_check.psycopg2, "connect", lambda url: conn)
    monkeypatch.setattr(query_check, "build_embedder", lambda settings: FakeEmbedder())
    # config.yaml enables the reranker: a fake one, so no model is downloaded or run on a GPU
    monkeypatch.setattr(factory, "_reranker", lambda model, device: LongestTextReranker())
    monkeypatch.setattr("sys.argv", ["query_check", "--db_url", "fake", "--query", "Q?", "--per_document",
                                     *extra_args])
    query_check.main()

    # k comes from config.yaml (answering.retriever: 2) unless overridden for this run
    assert capsys.readouterr().out.count("source=a.pdf") == k


def test_hybrid_retriever_brings_up_a_chunk_that_only_the_exact_words_point_to():
    conn = FakeConnection()
    passages = HybridRetriever(FakeEmbedder(), conn, top_k_per_doc=2).retrieve("faiss 400m")
    # by meaning alone: chunks 0 and 1; the exact terms lift chunk 2 (3rd by meaning) into the top 2
    assert sorted(p.chunk_index for p in passages) == [0, 2]
    assert [p.score for p in passages] == sorted((p.score for p in passages), reverse=True)


class LongestTextReranker:
    """Fake cross-encoder: prefers the longest passage."""

    def scores(self, query, texts):
        return [float(len(t)) for t in texts]


def test_reranking_retriever_keeps_the_passages_the_reranker_prefers_in_each_document():
    base = HybridRetriever(FakeEmbedder(), FakeConnection(), top_k_per_doc=5)
    retriever = RerankingRetriever(base, LongestTextReranker(), top_k_per_doc=2)
    assert isinstance(retriever, Retriever)
    passages = retriever.retrieve("anything")
    # the two longest of the 5 candidates, whatever their rank by the search
    assert sorted(p.text for p in passages) == sorted(HYBRID_CHUNKS, key=len)[-2:]


def test_hybrid_retriever_reads_the_chunk_texts_once():
    conn = FakeConnection()
    retriever = HybridRetriever(FakeEmbedder(), conn)
    retriever.retrieve("faiss")
    retriever.retrieve("400m")
    assert conn.params.count(None) == 1  # the BM25 texts query has no parameters


def test_llm_drafter_returns_a_draft_with_its_passages():
    draft = LLMDrafter(fake_llm("Answer [a.pdf].")).draft("Q?", [PASSAGE])
    assert draft == Draft(question="Q?", text="Answer [a.pdf].", passages=[PASSAGE])


def test_llm_decomposer_returns_claims():
    payload = json.dumps({"claims": [{"id": "c1", "claim": "X"}]})
    assert LLMDecomposer(fake_llm(payload)).decompose(Draft(question="Q?", text="X", passages=[])) \
        == [Claim(id="c1", claim="X")]


def test_llm_judge_sends_the_passages_and_returns_a_verdict():
    llm = fake_llm(VERDICT_JSON, model="judge-model")
    verdict = LLMJudge(llm).judge(Claim(id="c1", claim="X"), [PASSAGE])
    assert (verdict.verdict, verdict.verifier) == ("supported", "llm_judge:judge-model")
    assert "[Source: a.pdf" in llm.client.calls[0]["messages"][1]["content"]


def test_verifier_retrieves_then_judges_each_claim_in_order():
    retriever, judge = FakeRetriever(), FakeJudge()
    verdicts = list(LangGraphVerifier(retriever, judge).verify(claims(3)))
    assert retriever.queries == ["claim 1", "claim 2", "claim 3"]
    assert judge.seen == [("c1", [PASSAGE]), ("c2", [PASSAGE]), ("c3", [PASSAGE])]
    assert [v.claim_id for v in verdicts] == ["c1", "c2", "c3"]


def test_verifier_handles_more_than_twelve_claims():
    # LangGraph's default limit is 25 steps, i.e. 12 claims at 2 steps each
    assert len(list(LangGraphVerifier(FakeRetriever(), FakeJudge()).verify(claims(15)))) == 15


def test_verifier_with_no_claims_returns_no_verdicts():
    assert list(LangGraphVerifier(FakeRetriever(), FakeJudge()).verify([])) == []


def test_verifier_yields_each_verdict_as_soon_as_it_is_ready():
    judge = FakeJudge()
    verdicts = LangGraphVerifier(FakeRetriever(), judge).verify(claims(3))
    first = next(verdicts)
    # the first verdict arrives before the other claims are even judged
    assert first.claim_id == "c1"
    assert [claim_id for claim_id, _ in judge.seen] == ["c1"]
    assert [v.claim_id for v in verdicts] == ["c2", "c3"]


# --- retry on "unverifiable" ------------------------------------------------------

WIDE_PASSAGE = Passage(filename="b.pdf", source_type="peer_reviewed_paper", chunk_index=7,
                       text="The proof.", score=0.5)


class WideRetriever(FakeRetriever):
    def retrieve(self, query):
        self.queries.append(query)
        return [WIDE_PASSAGE]


class ScriptedJudge(FakeJudge):
    """Answers the given verdicts in order, one per call."""

    def __init__(self, *labels):
        super().__init__()
        self.labels = list(labels)

    def judge(self, claim, passages):
        self.seen.append((claim.id, passages))
        return Verdict(claim_id=claim.id, claim=claim.claim, verdict=self.labels.pop(0),
                       justification="fake", verifier="fake", evidence=passages)


def test_unverifiable_is_retried_once_with_the_wider_retriever():
    wide, judge = WideRetriever(), ScriptedJudge("unverifiable", "supported")
    [verdict] = LangGraphVerifier(FakeRetriever(), judge, wide).verify(claims(1))
    assert wide.queries == ["claim 1"]  # the claim text again, not the cited source
    assert judge.seen == [("c1", [PASSAGE]), ("c1", [WIDE_PASSAGE])]
    assert (verdict.verdict, verdict.attempts, verdict.evidence) == ("supported", 2, [WIDE_PASSAGE])


def test_the_retry_happens_at_most_once():
    judge = ScriptedJudge("unverifiable", "unverifiable")
    [verdict] = LangGraphVerifier(FakeRetriever(), judge, WideRetriever()).verify(claims(1))
    assert (verdict.verdict, verdict.attempts, len(judge.seen)) == ("unverifiable", 2, 2)


@pytest.mark.parametrize("label", ["supported", "contested"])
def test_other_verdicts_are_not_retried(label):
    wide = WideRetriever()
    judge = ScriptedJudge(label)
    if label == "contested":  # a contested verdict must cite both sides
        judge.judge = lambda claim, passages: Verdict(
            claim_id=claim.id, claim=claim.claim, verdict="contested", justification="fake",
            verifier="fake", supporting_sources=["a.pdf"], contradicting_sources=["b.pdf"])
    [verdict] = LangGraphVerifier(FakeRetriever(), judge, wide).verify(claims(1))
    assert (verdict.verdict, verdict.attempts, wide.queries) == (label, 1, [])


def test_without_a_retry_retriever_unverifiable_is_final():
    judge = ScriptedJudge("unverifiable")
    [verdict] = LangGraphVerifier(FakeRetriever(), judge).verify(claims(1))
    assert (verdict.verdict, verdict.attempts, len(judge.seen)) == ("unverifiable", 1, 1)


def test_a_retry_on_one_claim_does_not_leak_into_the_next():
    retriever, wide = FakeRetriever(), WideRetriever()
    judge = ScriptedJudge("unverifiable", "supported", "supported")
    verdicts = list(LangGraphVerifier(retriever, judge, wide).verify(claims(2)))
    assert [(v.claim_id, v.attempts) for v in verdicts] == [("c1", 2), ("c2", 1)]
    assert (retriever.queries, wide.queries) == (["claim 1", "claim 2"], ["claim 1"])


# --- second judgment on "error" ----------------------------------------------------

def test_an_error_is_judged_again_on_the_same_passages():
    retriever, wide, judge = FakeRetriever(), WideRetriever(), ScriptedJudge("error", "supported")
    [verdict] = LangGraphVerifier(retriever, judge, wide).verify(claims(1))
    assert judge.seen == [("c1", [PASSAGE]), ("c1", [PASSAGE])]
    assert (retriever.queries, wide.queries) == (["claim 1"], [])  # no new search
    assert (verdict.verdict, verdict.attempts) == ("supported", 1)


def test_an_error_is_judged_again_only_once():
    judge = ScriptedJudge("error", "error")
    [verdict] = LangGraphVerifier(FakeRetriever(), judge).verify(claims(1))
    assert (verdict.verdict, len(judge.seen)) == ("error", 2)


def test_an_error_on_the_wider_search_is_judged_again_too():
    judge = ScriptedJudge("unverifiable", "error", "supported")
    [verdict] = LangGraphVerifier(FakeRetriever(), judge, WideRetriever()).verify(claims(1))
    assert judge.seen == [("c1", [PASSAGE]), ("c1", [WIDE_PASSAGE]), ("c1", [WIDE_PASSAGE])]
    assert (verdict.verdict, verdict.attempts) == ("supported", 2)


def test_the_second_judgment_is_per_claim():
    judge = ScriptedJudge("error", "supported", "error", "supported")
    verdicts = list(LangGraphVerifier(FakeRetriever(), judge).verify(claims(2)))
    assert [v.verdict for v in verdicts] == ["supported", "supported"]


# --- counter search for the other side ----------------------------------------------

OTHER_PASSAGE = Passage(filename="c.pdf", source_type="peer_reviewed_paper", chunk_index=3,
                        text="The opposite finding.", score=0.4)


class QueryRetriever(FakeRetriever):
    """PASSAGE for the claim text, OTHER_PASSAGE for any other query (the counter query)."""

    def retrieve(self, query):
        self.queries.append(query)
        return [PASSAGE] if query.startswith("claim") else [PASSAGE, OTHER_PASSAGE]


class FakeCounterQuery:
    def __init__(self, query="opposite finding"):
        self.query, self.seen = query, []

    def write(self, claim, verdict):
        self.seen.append((claim.id, verdict.verdict))
        return self.query


class SourcedJudge(FakeJudge):
    """Answers the given (label, supporting, contradicting) in order, one per call."""

    def __init__(self, *answers):
        super().__init__()
        self.answers = list(answers)

    def judge(self, claim, passages):
        self.seen.append((claim.id, passages))
        label, sup, con = self.answers.pop(0)
        return Verdict(claim_id=claim.id, claim=claim.claim, verdict=label, justification="fake",
                       verifier="fake", supporting_sources=sup, contradicting_sources=con,
                       evidence=passages)


def test_a_supported_verdict_is_judged_again_with_the_other_side():
    retriever, counter = QueryRetriever(), FakeCounterQuery()
    judge = SourcedJudge(("supported", ["a.pdf"], []), ("contested", ["a.pdf"], ["c.pdf"]))
    [verdict] = LangGraphVerifier(retriever, judge, counter_query=counter).verify(claims(1))
    assert counter.seen == [("c1", "supported")]
    assert retriever.queries == ["claim 1", "opposite finding"]
    # the cited evidence, then only what the judge had not read
    assert judge.seen[1] == ("c1", [PASSAGE, OTHER_PASSAGE])
    assert (verdict.verdict, verdict.counter_query, verdict.attempts) == ("contested", "opposite finding", 1)


def test_a_contradicted_verdict_gets_the_counter_search_too():
    counter = FakeCounterQuery()
    judge = SourcedJudge(("contradicted", [], ["a.pdf"]), ("contradicted", [], ["a.pdf"]))
    [verdict] = LangGraphVerifier(QueryRetriever(), judge, counter_query=counter).verify(claims(1))
    assert counter.seen == [("c1", "contradicted")] and len(judge.seen) == 2
    assert verdict.counter_query == "opposite finding"


def test_only_the_cited_documents_passages_are_kept():
    # first verdict cites nothing from a.pdf: its passage is dropped, the new search brings it back
    judge = SourcedJudge(("supported", ["z.pdf"], []), ("supported", ["c.pdf"], []))
    LangGraphVerifier(QueryRetriever(), judge, counter_query=FakeCounterQuery()).verify(claims(1)).__next__()
    assert judge.seen[1] == ("c1", [PASSAGE, OTHER_PASSAGE])


def test_no_counter_query_keeps_the_verdict():
    judge = SourcedJudge(("supported", ["a.pdf"], []))
    [verdict] = LangGraphVerifier(QueryRetriever(), judge, counter_query=FakeCounterQuery(None)).verify(claims(1))
    assert (verdict.verdict, verdict.counter_query, len(judge.seen)) == ("supported", None, 1)


def test_a_counter_search_with_nothing_new_keeps_the_verdict():
    retriever = FakeRetriever()  # always [PASSAGE]: already read
    judge = SourcedJudge(("supported", ["a.pdf"], []))
    [verdict] = LangGraphVerifier(retriever, judge, counter_query=FakeCounterQuery()).verify(claims(1))
    assert retriever.queries == ["claim 1", "opposite finding"]
    assert (verdict.verdict, verdict.counter_query, len(judge.seen)) == ("supported", None, 1)


@pytest.mark.parametrize("answer", [("contested", ["a.pdf"], ["c.pdf"]), ("unverifiable", [], [])])
def test_contested_and_unverifiable_get_no_counter_search(answer):
    counter = FakeCounterQuery()
    LangGraphVerifier(QueryRetriever(), SourcedJudge(answer), counter_query=counter).verify(claims(1)).__next__()
    assert counter.seen == []


def test_without_a_counter_query_there_is_no_counter_search():
    retriever = QueryRetriever()
    list(LangGraphVerifier(retriever, SourcedJudge(("supported", ["a.pdf"], []))).verify(claims(1)))
    assert retriever.queries == ["claim 1"]


def test_the_counter_search_runs_once_per_claim():
    counter = FakeCounterQuery()
    judge = SourcedJudge(("supported", ["a.pdf"], []), ("supported", ["a.pdf"], []),
                         ("supported", ["a.pdf"], []), ("supported", ["a.pdf"], []))
    verdicts = list(LangGraphVerifier(QueryRetriever(), judge, counter_query=counter).verify(claims(2)))
    assert counter.seen == [("c1", "supported"), ("c2", "supported")] and len(judge.seen) == 4
    assert [v.counter_query for v in verdicts] == ["opposite finding", "opposite finding"]


def test_the_counter_search_follows_a_successful_retry():
    counter = FakeCounterQuery()
    judge = SourcedJudge(("unverifiable", [], []), ("supported", ["b.pdf"], []), ("supported", ["b.pdf"], []))
    [verdict] = LangGraphVerifier(QueryRetriever(), judge, WideRetriever(), counter).verify(claims(1))
    assert judge.seen[2] == ("c1", [WIDE_PASSAGE, PASSAGE, OTHER_PASSAGE])
    assert (verdict.attempts, verdict.counter_query) == (2, "opposite finding")

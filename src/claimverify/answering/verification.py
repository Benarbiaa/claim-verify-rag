"""
Claim verification — Step D (the heart of the project)
======================================================

For each atomic claim (the output of step C):
    1. TARGETED, PER-DOCUMENT retrieval (the claim's cited_source is not
       reused: where the draft claimed it came from is deliberately ignored,
       and the WHOLE corpus is searched independently).
    2. A judge (by default an LLM from ANOTHER family than the one that wrote
       the draft: answering.verifier.judge in config.yaml) gives a verdict,
       with a justification and its sources.

The Verifier receives its Retriever and its Judge (see the Interfaces
section); the current implementation runs a LangGraph graph per claim:
retrieve -> judge; an "error" verdict is judged once more on the same
passages; when the verdict is "unverifiable" and a wider retry_retriever
is configured, one more retrieve -> judge with it; and, when a counter
query is configured, a "supported" or "contradicted" verdict is judged
again with what a search for the other side finds.

Usage:
    # 1) Split an answer into claims (step C) and save them as JSON:
    python -m claimverify.answering.decomposition --draft_file draft.json --save_json claims.json

    # 2) Verify these claims (--db_url is optional when DB_URL is in .env, see config.py):
    python -m claimverify.answering.verification --claims_file claims.json
"""

import argparse
import json
from collections.abc import Iterator
from typing import Protocol, TypedDict, runtime_checkable

import psycopg2
from langgraph.graph import END, StateGraph
from openai import BadRequestError

from claimverify.answering.retrieval import Retriever, format_evidence
from claimverify.config import add_db_url_argument
from claimverify.contracts import (
    JUDGE_LABELS,
    VERDICT_ICONS,
    VERDICT_LABELS,
    Claim,
    Passage,
    Verdict,
    claims_to_verify,
)
from claimverify.llm import LLM
from claimverify.settings import add_config_argument, load_settings

VERDICT_SYSTEM_PROMPT = """You are a rigorous claim verifier (fact-checker). You are given a claim
and a set of source passages, potentially from MULTIPLE different documents. Judge the claim using
ONLY these passages: a claim you believe is true but that no passage addresses is "unverifiable".

IMPORTANT: Always respond in English, matching the language of the claim and evidence.

Verdict definitions (pick exactly one):
- "supported": at least one source clearly states or strongly implies the claim, and no source
  states something incompatible with it.
- "contradicted": the sources state something incompatible with the claim (a different number,
  name, date, direction of effect...), and no source supports it.
- "contested": the sources disagree with EACH OTHER on this claim: at least one supports it and at
  least one states something incompatible with it. Name the documents on each side.
- "unverifiable": no passage addresses the claim's subject, for or against. Absence of evidence
  is not contradiction.

A source that discusses a different technique, dataset or setting does NOT contradict the claim:
contradiction requires incompatible statements about the same thing. For example, a paper that
proposes a complementary method is not evidence against another paper's result.

A source that states something MORE BROADLY than the claim supports it: "any exercise improves
sleep" supports "running improves sleep". A weaker, hedged or relative statement is not
incompatible either: "price matters, but location often matters more" does not contradict "price
has a large effect on sales". Contradict only when the source makes the claim false: a different
number, name or date, or the opposite effect.

The source lists must match the verdict: "contradicted" needs at least one contradicting source,
"contested" needs at least one source on each side.

Respond ONLY with a valid JSON object, no text before or after, in this format:

{
  "verdict": "supported" | "contradicted" | "contested" | "unverifiable",
  "justification": "concise explanation, citing source documents by filename",
  "supporting_sources": ["filename.pdf", ...],
  "contradicting_sources": ["filename.pdf", ...]
}
"""


def debug_single_claim(claim_text: str, retriever: Retriever):
    """Prints in detail (full text + scores) the chunks retrieved for ONE
    claim, with no LLM call. Used to diagnose whether an "unverifiable"
    verdict comes from retrieval (the right chunk was not retrieved) or from
    the LLM's judgment (the chunk was there but misjudged)."""
    passages = retriever.retrieve(claim_text)

    print("=" * 100)
    print(f"CLAIM: {claim_text}")
    print("=" * 100)
    for p in passages:
        print(f"\n[score={p.score:.4f}] {p.filename} (#{p.chunk_index}, {p.source_type})")
        print(f"{'-' * 80}")
        print(p.text)
    print("\n" + "=" * 100)
    print(f"Total: {len(passages)} chunks from {len({p.filename for p in passages})} document(s)")


# ---------------------------------------------------------------------------
# Judging a claim with an LLM
# ---------------------------------------------------------------------------

def judge_with_llm(llm: LLM, claim: Claim, passages: list[Passage]) -> Verdict:
    """Asks the LLM for a verdict on a claim, given the passages.

    An unusable answer gives the verdict "error" (never "unverifiable", which
    is a conclusion about the sources): invalid or truncated JSON, unknown
    verdict, missing field, sources inconsistent with the verdict, or JSON
    rejected by the provider itself. The raw answer is kept.
    """
    user_message = f"""Claim to verify:
"{claim.claim}"

Source passages (from multiple documents, evaluated independently of the source originally
cited by the claim):

{format_evidence(passages)}
"""
    identity = {
        "claim_id": claim.id,
        "claim": claim.claim,
        "original_cited_source": claim.cited_source,
        "verifier": f"llm_judge:{llm.model}",
        "evidence": passages,
    }
    raw_text = ""
    try:
        raw_text = llm.chat(
            [
                {"role": "system", "content": VERDICT_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            json_mode=True,
        ) or ""
        data = json.loads(raw_text)
        if not isinstance(data, dict) or data.get("verdict") not in JUDGE_LABELS:
            raise ValueError(f"verdict missing or not one of the judge's {len(JUDGE_LABELS)} verdicts")
        return Verdict(**identity, **data)
    except BadRequestError as e:
        # In JSON mode, Groq can itself reject an answer that is not valid JSON
        # (often truncated). Other 400 errors remain errors.
        if "json_validate_failed" not in str(e):
            raise
        reason, raw_text = "JSON rejected by the provider", str(e)
    except (json.JSONDecodeError, TypeError, ValueError) as e:  # ValidationError inherits from it
        reason = f"{type(e).__name__}: {str(e).splitlines()[0]}"
    return Verdict(
        **identity,
        verdict="error",
        justification=f"Unusable judge answer ({reason}). Raw answer: {raw_text[:300]}",
    )


COUNTER_QUERY_SYSTEM_PROMPT = """You write ONE search query for a fact-checker who must look for
evidence on a given side of a claim. The user message gives the claim and the side to search for.

- Side "against": a statement a source would make if it DISAGREED with the claim: the opposite
  result, a different number, a failure case or a limit.
- Side "for": the claim's finding again, as a source would report it, in other words and in the
  field's technical vocabulary.

Rules:
- Write a finding with a direction ("X outperforms Y", "X reduces Z"), not a topic, not a list of
  keywords, not a question.
- Never just add "not" or "no" to the claim: search engines ignore negation, so the query would
  find the same passages again.
- Search only for the side asked: for side "for", never write what contradicts the claim.

Examples:
Claim: "Evening coffee has no effect on sleep."   Side: against
{"query": "evening caffeine intake shortens total sleep time"}
Claim: "Evening coffee shortens sleep."   Side: for
{"query": "caffeine consumed before bedtime reduces sleep duration"}

Respond ONLY with a valid JSON object, no text before or after: {"query": "..."}
"""

# The side the counter search looks for: the one the verdict did not find.
COUNTER_SIDE = {
    "supported": "against (the judge found the claim supported: look for a source that disagrees)",
    "contradicted": "for (the judge found the claim contradicted: look for a source that agrees)",
}


def counter_query_with_llm(llm: LLM, claim: Claim, verdict: Verdict) -> str | None:
    """Asks the LLM for a query that finds the other side of the verdict.

    Only the claim and the side are sent, not the judge's justification:
    with it, the LLM tends to restate the source the judge already read.
    None when the answer is unusable (invalid JSON, empty query, JSON
    rejected by the provider) or the verdict has no other side to search:
    the counter search is then skipped and the verdict kept. Other errors
    are raised.
    """
    side = COUNTER_SIDE.get(verdict.verdict)
    if side is None:
        return None
    user_message = f'''Claim: "{claim.claim}"
Side to search for: {side}
'''
    try:
        raw_text = llm.chat(
            [
                {"role": "system", "content": COUNTER_QUERY_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            json_mode=True,
        ) or ""
        query = json.loads(raw_text).get("query")
    except BadRequestError as e:
        if "json_validate_failed" not in str(e):
            raise
        return None
    except (json.JSONDecodeError, AttributeError):  # AttributeError: the JSON is not an object
        return None
    return query.strip() if isinstance(query, str) and query.strip() else None


# ---------------------------------------------------------------------------
# The Judge and Verifier interfaces, and their implementations
# ---------------------------------------------------------------------------
# The Verifier does "for each claim: find passages, then judge". It RECEIVES a
# Retriever and a Judge: either one, or the whole Verifier, can be replaced.
# The graph's state holds only data.

@runtime_checkable
class Judge(Protocol):
    """Interface: gives a verdict on a claim, given passages."""

    def judge(self, claim: Claim, passages: list[Passage]) -> Verdict: ...


class LLMJudge:
    """Implementation: an LLM (role "verify" of llm.py) with VERDICT_SYSTEM_PROMPT."""

    def __init__(self, llm: LLM):
        self.llm = llm

    def judge(self, claim: Claim, passages: list[Passage]) -> Verdict:
        return judge_with_llm(self.llm, claim, passages)


@runtime_checkable
class CounterQuery(Protocol):
    """Interface: writes a search query for the other side of a verdict (None: no query)."""

    def write(self, claim: Claim, verdict: Verdict) -> str | None: ...


class LLMCounterQuery:
    """Implementation: an LLM (role "counter" of llm.py) with COUNTER_QUERY_SYSTEM_PROMPT."""

    def __init__(self, llm: LLM):
        self.llm = llm

    def write(self, claim: Claim, verdict: Verdict) -> str | None:
        return counter_query_with_llm(self.llm, claim, verdict)


@runtime_checkable
class Verifier(Protocol):
    """Interface: gives a verdict for each claim."""

    def verify(self, claims: list[Claim]) -> Iterator[Verdict]:
        """Yields the verdicts one by one, as soon as each is ready (same order as the claims)."""
        ...


class ClaimState(TypedDict):
    """The graph's state: ONE claim (the graph runs once per claim)."""
    claim: Claim
    attempt: int                 # 1 = first search, 2 = the retry with the wider retriever
    passages: list[Passage]      # passages of the current attempt
    verdict: Verdict | None      # verdict of the current attempt
    rejudged: bool               # the judge was already asked again after an "error"
    countered: bool              # the counter search already ran
    rejudge_counter: bool        # it found a passage the judge had not read: judge again
    counter_query: str | None    # its query, recorded in the verdict it changed


class LangGraphVerifier:
    """Implementation: a LangGraph graph per claim, retrieve -> judge, with three
    kinds of second look (each at most once per claim):

        retrieve -> judge -> error, not rejudged yet?             -- yes --> rejudge -> judge
                          -> unverifiable, first attempt, wider
                             retry_retriever given?               -- yes --> widen -> retrieve
                          -> supported or contradicted, not
                             countered yet, counter_query given?  -- yes --> counter -> judge
                                                                             (or END: no new passage)
                          -> otherwise                            ---------> END

    - "error" (unusable judge answer): the judge is asked again on the SAME
      passages, once per claim. It is a failure of the judge, not a
      conclusion about the sources, and a new answer often fixes it.
    - "unverifiable": one more search with the wider retriever, then a new
      judgment. It targets wrong "unverifiable" verdicts caused by retrieval
      (the proof was in the corpus but not among the passages).
    - "supported" / "contradicted": a counter query (an LLM writes what the
      OTHER side would say) is searched, and the judge rereads the passages
      of the documents it cited plus what that query found. A conflict that
      the first search missed can then come out "contested".
    "contested" is kept: it already holds both sides."""

    def __init__(self, retriever: Retriever, judge: Judge,
                 retry_retriever: Retriever | None = None,
                 counter_query: CounterQuery | None = None):
        self.retriever = retriever
        self.judge = judge
        self.retry_retriever = retry_retriever
        self.counter_query = counter_query
        self.graph = self._build_graph()

    def _build_graph(self):
        def retrieve(state: ClaimState) -> dict:
            retriever = self.retriever if state["attempt"] == 1 else self.retry_retriever
            return {"passages": retriever.retrieve(state["claim"].claim)}

        def judge(state: ClaimState) -> dict:
            verdict = self.judge.judge(state["claim"], state["passages"])
            return {"verdict": verdict.model_copy(update={"attempts": state["attempt"],
                                                          "counter_query": state["counter_query"]})}

        def widen(state: ClaimState) -> dict:
            return {"attempt": state["attempt"] + 1}

        def rejudge(state: ClaimState) -> dict:
            return {"rejudged": True}

        def counter(state: ClaimState) -> dict:
            verdict = state["verdict"]
            query = self.counter_query.write(state["claim"], verdict)
            if not query:
                return {"countered": True, "rejudge_counter": False}
            # the evidence of the first verdict (its cited documents), then the other side
            cited = set(verdict.supporting_sources) | set(verdict.contradicting_sources)
            kept = [p for p in state["passages"] if p.filename in cited]
            seen = {(p.filename, p.chunk_index) for p in kept}
            new = [p for p in self.retriever.retrieve(query) if (p.filename, p.chunk_index) not in seen]
            if not any(p not in state["passages"] for p in new):
                # nothing the judge has not read already: the verdict stands
                return {"countered": True, "rejudge_counter": False}
            return {"countered": True, "rejudge_counter": True, "counter_query": query,
                    "passages": kept + new}

        def after_counter(state: ClaimState) -> str:
            return "judge" if state["rejudge_counter"] else "end"

        def after_judge(state: ClaimState) -> str:
            label = state["verdict"].verdict
            if label == "error" and not state["rejudged"]:
                return "rejudge"
            if state["countered"]:
                return "end"  # the verdict already accounts for the other side
            if label == "unverifiable" and self.retry_retriever is not None and state["attempt"] == 1:
                return "widen"
            if label in ("supported", "contradicted") and self.counter_query is not None:
                return "counter"
            return "end"

        graph = StateGraph(ClaimState)
        graph.add_node("retrieve", retrieve)
        graph.add_node("judge", judge)
        graph.add_node("widen", widen)
        graph.add_node("rejudge", rejudge)
        graph.add_node("counter", counter)
        graph.set_entry_point("retrieve")
        graph.add_edge("retrieve", "judge")
        graph.add_conditional_edges("judge", after_judge, {"rejudge": "rejudge", "widen": "widen",
                                                           "counter": "counter", "end": END})
        graph.add_edge("rejudge", "judge")
        graph.add_conditional_edges("counter", after_counter, {"judge": "judge", "end": END})
        graph.add_edge("widen", "retrieve")
        return graph.compile()

    def verify(self, claims: list[Claim]) -> Iterator[Verdict]:
        # One graph run per claim: each verdict is yielded as soon as its claim is done.
        for claim in claims:
            final = self.graph.invoke({"claim": claim, "attempt": 1, "passages": [], "verdict": None,
                                       "rejudged": False, "countered": False,
                                       "rejudge_counter": False, "counter_query": None})
            yield final["verdict"]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def read_claims_file(path: str) -> list[Claim]:
    """Reads the claims of a JSON file: the output of decomposition.py
    ({"claims": [...]}) or a plain list of claims."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    raw = data["claims"] if isinstance(data, dict) else data
    return [Claim.model_validate(c) for c in raw]


def print_summary(verdicts: list[Verdict]):
    counts = dict.fromkeys(VERDICT_LABELS, 0)
    for v in verdicts:
        counts[v.verdict] += 1

    print("\n" + "=" * 100)
    print("VERIFICATION SUMMARY")
    print("=" * 100)
    detail = ", ".join(f"{n} {label}" for label, n in counts.items() if n)
    print(f"Total: {len(verdicts)} claims — {detail}\n")

    for v in verdicts:
        print(f"[{VERDICT_ICONS[v.verdict]}] {v.claim_id} — {v.verdict.upper()}")
        print(f"    Claim: {v.claim}")
        print(f"    Justification: {v.justification}")
        if v.contradicting_sources:
            print(f"    Contradicting sources: {v.contradicting_sources}")
        print()


def main():
    # Local import: factory imports this module, importing it at the top would be circular.
    from claimverify.factory import build_embedder, build_retriever, build_verifier

    parser = argparse.ArgumentParser()
    parser.add_argument("--claims_file", type=str, default=None,
                         help="JSON file holding the claims (output of decomposition.py).")
    add_db_url_argument(parser)
    add_config_argument(parser)
    parser.add_argument("--save_json", type=str, default=None,
                         help="Optional path to save the verdicts as JSON.")
    parser.add_argument("--debug_claim", type=str, default=None,
                         help="Debug mode: prints the raw chunks retrieved for THIS claim text "
                              "(no LLM call), instead of running the full verification.")
    args = parser.parse_args()

    settings = load_settings(args.config)
    conn = psycopg2.connect(args.db_url)

    if args.debug_claim:
        retriever = build_retriever(settings.answering.verifier.retriever, build_embedder(settings),
                                    conn, "answering.verifier.retriever")
        debug_single_claim(args.debug_claim, retriever)
        conn.close()
        return

    if not args.claims_file:
        raise RuntimeError("--claims_file is required outside --debug_claim mode.")

    claims = claims_to_verify(read_claims_file(args.claims_file))

    verifier = build_verifier(settings, build_embedder(settings), conn)
    print(f"\nVerifying {len(claims)} claims ({settings.answering.verifier.judge.model})...\n")
    verdicts = list(verifier.verify(claims))
    conn.close()

    print_summary(verdicts)

    if args.save_json:
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump([v.model_dump() for v in verdicts], f, ensure_ascii=False, indent=2)
        print(f"Verdicts saved to {args.save_json}")


if __name__ == "__main__":
    main()
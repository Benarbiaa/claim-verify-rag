# Judge evaluation on the gold set

Judge: `qwen/qwen3.8-27b`. 10 claims, each verdict compared to its proven label.
A smoke test (2 claims per category): read the counts, not percentages.

**Correct verdicts: 9/10.** This run: 10 judge calls, 42301 tokens, 252 s of rate-limit waits.

## By category

| Category | Correct |
|---|---|
| single_source | 2/2 |
| perturbed_fact | 2/2 |
| cross_source_conflict | 0/1 |
| complementary | 3/3 |
| out_of_corpus | 2/2 |

False contradictions on complementary claims: 0/3.

## Confusion matrix (rows: expected, columns: judge)

| expected \ judge | supported | contradicted | contested | unverifiable | error |
|---|---|---|---|---|---|
| supported | 5 | · | · | · | · |
| contradicted | · | 2 | · | · | · |
| contested | · | 1 | · | · | · |
| unverifiable | · | · | · | 2 | · |

## Why the wrong verdicts are wrong

- retrieval: proof not read: 1

## Every claim

| Id | Category | Expected | Judge | Proof read | Sources | Cause | Justification |
|---|---|---|---|---|---|---|---|
| g01 | single_source | supported | ✓ supported | yes | ok | – | The source lewis-rag-neurips2020.pdf explicitly states that the RAG model uses a 'Dense Passage Retriever [26], henceforth DPR' to provide latent documents and a 'seq2seq model (BART [32])' to generate the output. This d |
| g02 | single_source | supported | ✓ supported | yes | ok | – | The source document 'vectara-semantic-chunking-naacl2025.pdf' explicitly states in Section 4.3 (Evidence Retrieval) that the 'Fixed-size Chunker performed best on 3 out of 5 datasets' and that 'the performance difference |
| g03 | perturbed_fact | contradicted | ✓ contradicted | yes | ok | – | The source document lumberchunker-emnlp2024.pdf explicitly states that the threshold θ = 550 leads to the best performance, achieving the highest DCG@k scores. It further states that the threshold θ = 1000 performs the w |
| g04 | perturbed_fact | contradicted | ✓ contradicted | yes | ok | – | The source lewis-rag-neurips2020.pdf explicitly states that in the RAG model introduced by the authors, the non-parametric memory is a dense vector index of Wikipedia, not the Common Crawl web corpus. While other sources |
| g05 | complementary | supported | ✓ supported | **no** | ok | – | Multiple sources explicitly state that the method of splitting documents into chunks significantly impacts retrieval quality. 'lumberchunker-emnlp2024.pdf' states that 'ineffective chunking strategies can lead to chunks  |
| g06 | cross_source_conflict | contested | ✗ contradicted | **no** | wrong | retrieval: proof not read | The claim states that content-based chunking (semantic chunking) 'consistently improves retrieval'. The source 'vectara-semantic-chunking-naacl2025.pdf' explicitly contradicts this, stating that 'there is no systematic e |
| g07 | complementary | supported | ✓ supported | yes | ok | – | The source 'anthropic-contextual-retrieval.md' explicitly states that the Contextual Retrieval method (which involves adding context to chunks before indexing) reduces failed retrievals by 49% (approximately half) and by |
| g08 | complementary | supported | ✓ supported | yes | ok | – | The claim is directly supported by anthropic-contextual-retrieval.md, which states that "Splitting documents into small chunks can strip away context" and provides an example where a chunk lacks necessary context (compan |
| g09 | out_of_corpus | unverifiable | ✓ unverifiable | – | ok | – | The provided source passages discuss RAG (Retrieval-Augmented Generation), LumberChunker, Contextual Retrieval, and Vectara Semantic Chunking. None of the passages mention the ColBERT model, its token-level embedding str |
| g10 | out_of_corpus | unverifiable | ✓ unverifiable | – | ok | – | The provided source passages do not contain the specific formula or definition for Reciprocal Rank Fusion (RRF). While 'anthropic-contextual-retrieval.md' mentions 'rank fusion' as a step in combining embeddings and BM25 |

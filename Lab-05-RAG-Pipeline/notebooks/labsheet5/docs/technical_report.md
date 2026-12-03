# Campus Compass: enhanced RAG evaluation

## Method

The enhanced retriever combines Chroma vector search and an in-process BM25
ranker. Reciprocal Rank Fusion merges the two top-15 lists. A weighted reranker
then uses normalized fused rank, dense rank, and BM25 rank to select the top
five evidence chunks. The dense-only baseline uses Chroma's top-five results.
Both methods feed the same grounded answer prompt and Ollama model.

The evaluation set contains six questions tied to source pages in the Computing
Awards Handbook. Retrieval is measured by Recall@5 and MRR. Latency is measured
for retrieval only and excludes answer generation.

## Results

Results from one local run on the included six-question set (`evaluation/results.json`):

| Retriever | Recall@5 | MRR | Mean retrieval latency |
|---|---:|---:|---:|
| Dense baseline | 1.0000 | 0.8889 | 904.61 ms |
| Hybrid enhanced | 1.0000 | 1.0000 | 837.30 ms |

Both methods retrieved a supporting handbook page for all six questions. The
hybrid method ranked a supporting page first for all six, versus five of six
for the dense baseline. The latency readings are a single small run and can be
affected by model warm-up, caching, and machine load; they do not establish a
latency improvement.

A live answer smoke test for the Software Engineering guidelines question
returned the ACM and IEEE guidelines stated on handbook page 9. Aggregate
answer correctness has not been scored; assess generated answers manually
against the reference answers before presenting correctness as an experimental
metric.

## Limitations

- The dataset has only six questions from one handbook.
- The PDF is digitally searchable; scanned PDFs need OCR.
- BM25 scans all indexed chunks for each query, which may be costly at larger
  corpus sizes.
- The reranker is a deterministic rank-fusion reranker rather than a learned
  cross-encoder. This avoids extra model dependencies but may be less precise.
- No aggregate human answer-correctness or abstention score is claimed.

Run `python evaluate.py` to regenerate the retrieval metrics after modifying
documents or retrieval code.

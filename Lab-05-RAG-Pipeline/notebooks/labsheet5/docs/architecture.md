# Campus Compass enhanced RAG architecture

```mermaid
flowchart TD
    U[Question] --> R{Retrieval mode}
    R -->|Dense baseline| V[Chroma vector search]
    R -->|Hybrid enhanced| B[BM25 keyword search over indexed chunks]
    R -->|Hybrid enhanced| V
    B --> F[Reciprocal Rank Fusion]
    V --> F
    F --> RR[Weighted rank-based reranking]
    RR --> C[Top evidence chunks with source and page]
    V --> C
    C --> P[Grounded answer prompt]
    P --> L[Ollama Llama 3.2]
    L --> A[Answer and cited source excerpts]
    D[PDF/TXT/Markdown] --> X[Extract text and split with overlap]
    X --> E[Ollama Qwen3 embeddings]
    E --> DB[(ChromaDB)]
    X --> DB
    DB --> V
```

## Retrieval method

The dense baseline returns the top five Chroma vector matches. The enhanced
mode independently ranks the indexed chunks with BM25 and vector similarity,
merges both candidate lists using reciprocal rank fusion, then reranks the
merged candidates using the fused score and each retriever's rank. The
retrieval scores are normalized by rank, so the two retrievers do not need
compatible raw score scales.

BM25 helps with exact academic terminology, module codes, and phrases that may
not be semantically close. Vector retrieval helps with paraphrases. RRF
preserves candidates that rank well in either list; the final rerank favors
chunks supported by both lists while retaining strong single-retriever
matches. Source filename and page metadata are retained for evidence display.

## Evaluation

`evaluation/questions.json` contains reference answers and relevant handbook
pages. `python evaluate.py` compares dense baseline and hybrid retrieval using
Recall@5, mean reciprocal rank, and retrieval latency. Generated answer
correctness should be scored by a human against the reference answers; the
application does not claim an automatic correctness score.

The current evaluation set covers one handbook and is small. Results should not
be generalized to other faculties, languages, scanned PDFs, or larger corpora
without additional data and testing. BM25 currently scans the indexed chunks at
query time, so a persistent lexical index would be preferable for very large
collections.

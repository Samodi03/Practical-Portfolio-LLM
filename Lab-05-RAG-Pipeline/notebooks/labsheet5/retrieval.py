import math
import re
from dataclasses import dataclass

from langchain_core.documents import Document


TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", re.IGNORECASE)
BM25_K1 = 1.5
BM25_B = 0.75
RRF_CONSTANT = 60


@dataclass
class RetrievalHit:
    document: Document
    score: float
    dense_rank: int | None
    bm25_rank: int | None
    fusion_score: float


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.casefold())


def document_key(document: Document) -> tuple[str, str, str]:
    metadata = document.metadata
    return (
        str(metadata.get("source", "")),
        str(metadata.get("page", "")),
        document.page_content,
    )


def bm25_rank(
    query: str, documents: list[Document]
) -> list[tuple[Document, float]]:
    query_terms = tokenize(query)
    if not documents or not query_terms:
        return []

    tokenized_documents = [tokenize(document.page_content) for document in documents]
    document_count = len(tokenized_documents)
    average_length = (
        sum(map(len, tokenized_documents)) / document_count if document_count else 0
    )
    if average_length == 0:
        return [(document, 0.0) for document in documents]

    document_frequencies: dict[str, int] = {}
    for tokens in tokenized_documents:
        for term in set(tokens):
            document_frequencies[term] = document_frequencies.get(term, 0) + 1

    ranked = []
    for document, tokens in zip(documents, tokenized_documents):
        term_frequencies: dict[str, int] = {}
        for term in tokens:
            term_frequencies[term] = term_frequencies.get(term, 0) + 1

        score = 0.0
        length = len(tokens)
        for term in query_terms:
            frequency = term_frequencies.get(term, 0)
            if not frequency:
                continue
            doc_frequency = document_frequencies[term]
            inverse_document_frequency = math.log(
                1 + (document_count - doc_frequency + 0.5) / (doc_frequency + 0.5)
            )
            denominator = frequency + BM25_K1 * (
                1 - BM25_B + BM25_B * length / average_length
            )
            score += (
                inverse_document_frequency
                * frequency
                * (BM25_K1 + 1)
                / denominator
            )
        ranked.append((document, score))

    return sorted(ranked, key=lambda item: item[1], reverse=True)


def reciprocal_rank_fusion(
    rankings: list[list[Document]], constant: int = RRF_CONSTANT
) -> dict[tuple[str, str, str], float]:
    fused: dict[tuple[str, str, str], float] = {}
    for ranking in rankings:
        seen = set()
        for rank, document in enumerate(ranking, start=1):
            key = document_key(document)
            if key in seen:
                continue
            seen.add(key)
            fused[key] = fused.get(key, 0.0) + 1 / (constant + rank)
    return fused


def hybrid_rerank(
    query: str,
    documents: list[Document],
    dense_results: list[tuple[Document, float]],
    k: int = 5,
    candidate_k: int = 15,
) -> list[RetrievalHit]:
    lexical_results = bm25_rank(query, documents)[:candidate_k]
    dense_results = dense_results[:candidate_k]
    lexical_rank = {
        document_key(document): rank
        for rank, (document, _) in enumerate(lexical_results, start=1)
    }
    dense_rank = {
        document_key(document): rank
        for rank, (document, _) in enumerate(dense_results, start=1)
    }

    candidates = {}
    for document, _ in lexical_results + dense_results:
        candidates[document_key(document)] = document

    fusion_scores = reciprocal_rank_fusion(
        [
            [document for document, _ in dense_results],
            [document for document, _ in lexical_results],
        ]
    )
    max_fusion_score = max(fusion_scores.values(), default=1.0)

    hits = []
    for key, document in candidates.items():
        fused = fusion_scores.get(key, 0.0)
        dense_position = dense_rank.get(key)
        lexical_position = lexical_rank.get(key)
        dense_rank_score = 1 / dense_position if dense_position else 0.0
        lexical_rank_score = 1 / lexical_position if lexical_position else 0.0
        rerank_score = (
            0.45 * fused / max_fusion_score
            + 0.25 * dense_rank_score
            + 0.30 * lexical_rank_score
        )
        hits.append(
            RetrievalHit(
                document=document,
                score=rerank_score,
                dense_rank=dense_position,
                bm25_rank=lexical_position,
                fusion_score=fused,
            )
        )

    return sorted(hits, key=lambda hit: hit.score, reverse=True)[:k]


def dense_only_hits(
    dense_results: list[tuple[Document, float]], k: int = 5
) -> list[RetrievalHit]:
    return [
        RetrievalHit(
            document=document,
            score=1 / rank,
            dense_rank=rank,
            bm25_rank=None,
            fusion_score=0.0,
        )
        for rank, (document, _) in enumerate(dense_results[:k], start=1)
    ]

from time import perf_counter

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from ingest import get_vectorstore
from retrieval import RetrievalHit, dense_only_hits, hybrid_rerank


MODEL_NAME = "llama3.2:3b"

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful university knowledge assistant. Answer only from "
            "the provided context. If the context does not contain the answer, "
            "say that you cannot find it in the uploaded documents.",
        ),
        (
            "human",
            "Question: {question}\n\n"
            "Context:\n{context}\n\n"
            "Answer clearly and concisely.",
        ),
    ]
)


def format_documents(documents: list) -> str:
    formatted = []
    for document in documents:
        source = document.metadata.get("source", "Unknown")
        page = document.metadata.get("page")
        label = f"{source} (page {page})" if page else source
        formatted.append(f"[Source: {label}]\n{document.page_content}")
    return "\n\n".join(formatted)


def retrieve_documents(
    question: str, k: int = 5, mode: str = "hybrid", candidate_k: int = 15
) -> tuple[list[RetrievalHit], float]:
    if mode not in {"hybrid", "dense"}:
        raise ValueError(f"Unknown retrieval mode: {mode}")

    started = perf_counter()
    vectorstore = get_vectorstore()
    corpus_result = vectorstore.get(include=["documents", "metadatas"])
    corpus = [
        Document(page_content=text, metadata=metadata or {})
        for text, metadata in zip(
            corpus_result["documents"], corpus_result["metadatas"]
        )
        if text
    ]
    if not corpus:
        raise RuntimeError("No indexed document chunks found. Upload and index a document first.")

    dense_results = vectorstore.similarity_search_with_score(
        question, k=min(candidate_k, len(corpus))
    )
    if mode == "dense":
        hits = dense_only_hits(dense_results, k=k)
    else:
        hits = hybrid_rerank(
            question,
            corpus,
            dense_results,
            k=k,
            candidate_k=candidate_k,
        )
    return hits, (perf_counter() - started) * 1000


def answer_question(question: str, k: int = 5, mode: str = "hybrid") -> dict:
    hits, retrieval_latency_ms = retrieve_documents(question, k=k, mode=mode)
    sources = [hit.document for hit in hits]
    llm = ChatOllama(model=MODEL_NAME, temperature=0)

    chain = PROMPT | llm | StrOutputParser()
    answer = chain.invoke(
        {"question": question, "context": format_documents(sources)}
    )

    return {
        "answer": answer,
        "sources": sources,
        "retrieval_hits": hits,
        "retrieval_latency_ms": retrieval_latency_ms,
        "retrieval_mode": mode,
    }


if __name__ == "__main__":
    while True:
        question = input("\nAsk a university question (or 'exit'): ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        result = answer_question(question)
        print(f"\nAnswer:\n{result['answer']}")

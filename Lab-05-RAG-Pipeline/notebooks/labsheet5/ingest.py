import hashlib
from pathlib import Path
from typing import Iterable

import pymupdf
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "university_documents"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"


def load_pdf(path: Path) -> list[Document]:
    pdf = pymupdf.open(path)
    documents = []
    try:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": path.name, "page": page_number},
                    )
                )
    finally:
        pdf.close()
    return documents


def load_text_file(path: Path) -> list[Document]:
    return [
        Document(
            page_content=path.read_text(encoding="utf-8", errors="replace").strip(),
            metadata={"source": path.name},
        )
    ]


def load_document(path: Path) -> list[Document]:
    if path.suffix.lower() == ".pdf":
        return load_pdf(path)
    if path.suffix.lower() in {".txt", ".md"}:
        return load_text_file(path)
    return []


def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=EMBEDDING_MODEL)


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
    )


def ingest_paths(paths: Iterable[Path], clear: bool = False) -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    if clear:
        get_vectorstore().delete_collection()

    documents: list[Document] = []
    source_names = []
    for path in paths:
        path = Path(path)
        if path.exists():
            loaded = load_document(path)
            if loaded:
                documents.extend(loaded)
                source_names.append(path.name)

    if not documents:
        return 0

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    vectorstore = get_vectorstore()
    for source in set(source_names):
        vectorstore.delete(where={"source": source})
    ids = [
        hashlib.sha256(
            f"{chunk.metadata.get('source', '')}\0{index}\0{chunk.page_content}".encode(
                "utf-8"
            )
        ).hexdigest()
        for index, chunk in enumerate(chunks)
    ]
    vectorstore.add_documents(chunks, ids=ids)
    return len(chunks)


def ingest_documents(clear: bool = False) -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    paths = [
        path
        for path in DATA_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in {".pdf", ".txt", ".md"}
    ]
    return ingest_paths(paths, clear=clear)


if __name__ == "__main__":
    print(f"Ingesting files from {DATA_DIR}")
    count = ingest_documents(clear=False)
    print(f"Ingestion complete: {count} chunks indexed")

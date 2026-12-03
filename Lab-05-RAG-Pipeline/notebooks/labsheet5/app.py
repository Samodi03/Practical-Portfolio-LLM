from pathlib import Path

import streamlit as st

from ingest import (
    DATA_DIR,
    ingest_paths,
)
from rag_pipeline import answer_question


st.set_page_config(page_title="Campus Compass", page_icon="🧭", layout="wide")

st.markdown(
    """
    <style>
    .stApp {background: linear-gradient(135deg, #f5f8fc 0%, #ffffff 55%);}
    .block-container {padding-top: 2rem; max-width: 1050px;}
    h1 {color: #17324d; letter-spacing: -0.04em;}
    [data-testid="stChatMessage"] {
        border: 1px solid #e5ebf2;
        border-radius: 14px;
        background-color: rgba(255, 255, 255, 0.88);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #edf4fa 0%, #f8fafc 100%);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🧭 Campus Compass")
st.caption("Navigate your university knowledge — answers grounded in your documents.")

with st.sidebar:
    st.header("📚 Knowledge library")
    retrieval_mode_label = st.radio(
        "Retrieval strategy",
        ["Hybrid enhanced (BM25 + vector)", "Dense baseline"],
        help=(
            "The enhanced strategy combines keyword and semantic search with "
            "rank fusion and reranking."
        ),
    )
    retrieval_mode = (
        "hybrid"
        if retrieval_mode_label.startswith("Hybrid")
        else "dense"
    )
    uploaded_files = st.file_uploader(
        "Upload PDF or text documents",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if st.button("Index uploaded documents", use_container_width=True):
        if not uploaded_files:
            st.warning("Choose at least one document.")
        else:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            saved_paths = []
            for uploaded_file in uploaded_files:
                destination = DATA_DIR / Path(uploaded_file.name).name
                destination.write_bytes(uploaded_file.getbuffer())
                saved_paths.append(destination)

            with st.spinner("Extracting text and creating embeddings..."):
                try:
                    count = ingest_paths(saved_paths)
                    st.success(f"Indexed {count} text chunks.")
                except Exception as exc:
                    st.error(f"Could not index documents: {exc}")

    if DATA_DIR.exists():
        files = sorted(
            path.name
            for path in DATA_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in {".pdf", ".txt", ".md"}
        )
        st.subheader("Data folder")
        if files:
            for filename in files:
                st.write(f"📄 {filename}")
        else:
            st.caption("No documents indexed yet.")

    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    avatar = "🧭" if message["role"] == "assistant" else None
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

question = st.chat_input("What would you like to find in your documents?")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🧭"):
        with st.spinner("Searching documents..."):
            try:
                result = answer_question(question, mode=retrieval_mode)
                st.markdown(result["answer"])
                st.caption(
                    f"{retrieval_mode_label} · "
                    f"retrieval {result['retrieval_latency_ms']:.0f} ms"
                )

                if result["sources"]:
                    with st.expander("View sources"):
                        for hit in result["retrieval_hits"]:
                            document = hit.document
                            source = document.metadata.get("source", "Unknown")
                            page = document.metadata.get("page")
                            label = f"{source}, page {page}" if page else source
                            st.markdown(
                                f"**{label}** · relevance {hit.score:.3f}"
                            )
                            st.caption(document.page_content[:500])
            except Exception as exc:
                st.error(
                    "RAG is unavailable. Confirm Ollama is running, both "
                    "models are installed, and documents have been indexed."
                )
                st.caption(str(exc))
                result = {"answer": "Unable to answer this question right now."}

    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"]}
    )

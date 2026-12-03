# Campus Compass: Enhanced University RAG

Campus Compass answers questions from university documents with a hybrid
retrieval architecture. It combines BM25 keyword search (for exact module
codes and terminology) with ChromaDB vector search (for semantic matches),
fuses their rankings with Reciprocal Rank Fusion (RRF), then reranks the
candidates before sending the strongest evidence to the Ollama model.

The sidebar lets you switch between **Hybrid enhanced** and **Dense baseline**
retrieval for demonstrations and comparisons.

## Setup

1. Install Python 3.12.
2. Create and activate a virtual environment:

   ```powershell
   py -3.12 -m venv rag_env
   .\rag_env\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Install Ollama and pull the required models:

   ```powershell
   ollama pull llama3.2:3b
   ollama pull qwen3-embedding:0.6b
   ```

5. Start Ollama, then verify it:

   ```powershell
   ollama list
   ```

## Run

Put PDFs and supported text files in the `data` folder, then index them:

```powershell
python ingest.py
```

Run the command-line RAG application (hybrid retrieval by default):

```powershell
python rag_pipeline.py
```

Run the Streamlit interface:

```powershell
streamlit run app.py
```

You can also upload PDF, TXT or Markdown files directly from the Streamlit sidebar.

## Architecture and evaluation

- [Architecture diagram and methodology](docs/architecture.md)
- [Evaluation report and measured results](docs/technical_report.md)
- [Evaluation questions and reference answers](evaluation/questions.json)
- Run `python evaluate.py` after indexing documents and starting Ollama to
  compare Recall@5, MRR and retrieval latency for dense baseline and hybrid
  retrieval. Results are saved to `evaluation/results.json`.
- Run `python -m unittest discover -s tests -v` to run the retrieval and
  ingestion tests.

The evaluation script measures retrieval against the supplied handbook
questions. Answer correctness should be assessed against the reference answers;
no experimental scores are included until the script has been run on the target
machine.

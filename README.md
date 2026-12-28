# RAGit — Local Hybrid RAG Research Assistant

A modular, local-first Retrieval-Augmented Generation (RAG) engine and FastAPI backend built from scratch without heavy orchestration frameworks. Designed for accurate, cited question-answering over technical research papers.

---

## Key Features

- **Two-Stage Hybrid Retrieval:**
  1. **Recall Stage:** Combines semantic vector search (`ChromaDB` + `BAAI/bge-small-en-v1.5` on Apple Silicon `mps`) with lexical keyword search (`BM25Okapi`), merged via **Reciprocal Rank Fusion (RRF)**.
  2. **Precision Stage:** Reranks top candidates using a local Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2` on `mps`) to surface the exact supporting passage.
- **Metadata Filtering:** Optionally restrict searches and chat queries to a single document by `filename`.
- **Grounded Generation & Citations:** Powered by `gemini-3.5-flash-lite` with strict system prompting to cite exact filenames and page numbers, plus multi-turn conversation memory via `previous_interaction_id`.
- **FastAPI Backend:** Clean REST API exposing `/health`, `/search`, and `/chat` endpoints with automatic Swagger UI documentation at `/docs`.
- **Quantified Evaluation Suite:** Custom `eval.py` + `eval.json` benchmark measuring **Hit Rate@5** and **MRR@5**.

---

## Benchmark Results

Evaluated against **15 hyperspecific technical questions** across 9 research papers (covering RAG foundations, RAFT, RankRAG, PEFT/LoRA, domain adaptation, and Agentic RAG):

| Metric | Score |
| :--- | :--- |
| **Hit Rate@5** | **14 / 15 (93.3%)** |
| **MRR@5** | **0.760** |
| **Top-1 Hits** | **10 / 15** |

---

## Architecture & Tech Stack

- **Document Parsing:** PyMuPDF (`pymupdf`)
- **Vector Store:** ChromaDB (persistent local index, 3,246 vectors)
- **Embeddings:** `BAAI/bge-small-en-v1.5` (`sentence-transformers`, MPS accelerated)
- **Lexical Search:** `rank-bm25` (`BM25Okapi`)
- **Fusion:** Reciprocal Rank Fusion (RRF, $k = 60$)
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **LLM:** Google Gemini (`gemini-3.5-flash-lite` via `google-genai`)
- **API Framework:** FastAPI + Uvicorn + Pydantic
- **Package Management:** `uv`

---

## Project Structure

```text
RAGit/
├── chroma_db/          # Persistent ChromaDB vector store
├── code/
│   ├── ingestion.py    # PDF parsing and text extraction
│   ├── pipeline.py     # Chunking, embedding, and ChromaDB indexing
│   ├── retriever.py    # Hybrid search (Vector + BM25 + RRF + Cross-Encoder)
│   ├── chat.py         # Terminal-based multi-turn RAG chat loop
│   ├── main.py         # FastAPI server (/health, /search, /chat)
│   ├── eval.py         # Automated Hit Rate@5 and MRR@5 evaluator
│   └── eval.json       # 15 ground-truth evaluation questions
├── pyproject.toml      # Project dependencies
└── uv.lock             # Locked dependency tree
```

---

## Getting Started

### 1. Prerequisites
- Python 3.10+
- [`uv`](https://docs.astral.sh/uv/) package manager
- A Google Gemini API key (`GEMINI_API_KEY`)

### 2. Install Dependencies
```bash
uv sync
```

### 3. Set Environment Variables
Create a `.env` file in the project root (or export in your shell):
```bash
export GEMINI_API_KEY="your_api_key_here"
```

### 4. Run the FastAPI Server
Navigate into the `code/` directory and start Uvicorn:
```bash
cd code
uvicorn main:app --reload
```
Open the interactive API documentation at **`http://127.0.0.1:8000/docs`**.

---

## API Endpoints

### `GET /health`
Verifies that the server is running.
```json
{ "status": "ok" }
```

### `POST /search`
Runs Hybrid Search (Vector + BM25 + RRF) followed by Cross-Encoder reranking.

**Request:**
```json
{
  "query": "how much CPU RAM did FAISS require before and after compression?",
  "top_k": 5,
  "filename": null
}
```

**Response:** Returns the top `k` ranked chunks with `id`, `text`, `metadata` (`filename`, `page`, `title`), and `rerank_score`.

### `POST /chat`
Retrieves the top `k` chunks, generates a grounded answer with `gemini-3.5-flash-lite`, and returns exact source citations alongside an `interaction_id` for multi-turn follow-ups.

**Request:**
```json
{
  "query": "In the original RAG paper, which library and GPU setup were used for training?",
  "top_k": 5,
  "filename": null,
  "previous_interaction_id": null
}
```

---

## Running the Evaluation Suite
To verify retrieval quality against the 15-question benchmark:
```bash
python code/eval.py
```
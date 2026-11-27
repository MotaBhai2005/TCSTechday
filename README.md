# Gemini RAG Competition Boilerplate (Python + React.js)

A clean, modular Python + Gemini API (`google-genai`) Retrieval-Augmented Generation (RAG) starter with a **React.js + Vite** web interface, streaming responses, inline source citations, and multi-key rotation.

## Features
- **Official Gemini SDK (`google-genai`)**: Uses `gemini-3.8-flash` (configurable) for generation and `gemini-embedding-001` (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`) for semantic search.
- **Multi-Key Rotation & 429 Failover**: Configure one `GEMINI_API_KEY` or multiple `GEMINI_API_KEYS` in `.env` (or in the Web UI) for automatic round-robin & rate-limit failover.
- **Multi-Format Document Ingestion**: Upload `.pdf`, `.docx`, `.txt`, `.md`, `.csv`, `.json`, `.py`, `.log` files or paste raw text directly.
- **Persistent Local Vector Store**: Fast normalized NumPy cosine-similarity search stored in `data/` (`embeddings.npy` + `metadata.json`), with zero heavy database setup.
- **React.js + Vite Frontend + Flask Backend**: Streaming SSE chat, drag-and-drop file upload, source citation inspection, and live parameter tuning.

## Quick Start

### 1. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure your Gemini API key(s)
Copy `.env.example` to `.env`:
```bash
copy .env.example .env
```
Edit `.env` and add your key from [Google AI Studio](https://aistudio.google.com/apikey):
```env
GEMINI_API_KEY=your_api_key_here
# Optional: comma-separated keys for round-robin & 429 failover
# GEMINI_API_KEYS=key1,key2,key3
```
*(You can also add/update keys directly inside the React UI via **Configure API Keys**.)*

### 3. Install & run the React frontend
**Option A — Development mode (hot-reloading Vite + Python API):**
Terminal 1 (backend):
```bash
python app.py
```
Terminal 2 (React frontend at `http://localhost:5173`, proxies `/api` to `:8000`):
```bash
cd frontend
npm install
npm run dev
```

**Option B — Single-server production build (serves React `frontend/dist` from Python):**
```bash
cd frontend
npm install
npm run build
cd ..
python app.py
```
Then open [http://127.0.0.1:8000](http://127.0.0.1:8000).

## Project Structure
```text
├── app.py                        # Flask server + REST & SSE streaming endpoints
├── rag/
│   ├── config.py                 # Settings + thread-safe Gemini API KeyPool
│   ├── document_loader.py        # PDF/DOCX/text extraction + overlapping chunker
│   ├── vector_store.py           # Persistent NumPy cosine-similarity vector store
│   └── pipeline.py               # Ingestion, batched embeddings, retrieval & generation
├── frontend/
│   ├── package.json              # React 19 + Vite config
│   ├── vite.config.js            # Dev proxy (/api -> http://127.0.0.1:8000)
│   └── src/
│       ├── App.jsx               # Root state, SSE streaming & API integration
│       ├── App.css               # Responsive dark-mode UI styles
│       ├── components/
│       │   ├── Sidebar.jsx       # Key status, drag-drop upload & RAG knobs
│       │   ├── ChatArea.jsx      # Streaming chat & source citation cards
│       │   └── Modals.jsx        # API key pool & raw text modals
│       └── utils/markdown.js     # Markdown renderer
├── sample_docs/
│   └── competition_brief.md      # Ready-to-use sample knowledge base file
├── tests/
│   └── test_rag.py               # Offline pytest suite with mocked Gemini client
├── .env.example
└── requirements.txt
```

## Running Tests
```bash
python -m pytest -v
```

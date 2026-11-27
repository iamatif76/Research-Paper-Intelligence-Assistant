# Research Paper Intelligence Assistant Using Retrieval-Augmented Generation (RAG)

A full-stack, evidence-grounded AI research assistant built for reading, searching, summarizing, comparing, and analyzing academic research papers in PDF format.

---

## Key Features

- **PDF Ingestion & Processing (`PyMuPDF` + Optional `Tesseract OCR`)**:
  - Multi-PDF upload with file type, size, and `%PDF-` header validation
  - Page-wise text extraction, title/author/year metadata parsing, and section heading detection
  - SHA-256 duplicate document detection
  - Scanned PDF detection with optional Tesseract OCR fallback
- **Semantic Search & RAG Pipeline (`Sentence Transformers` + `FAISS`)**:
  - Configurable embedding models (`all-MiniLM-L6-v2` default, `BAAI/bge-small-en-v1.5`, `all-mpnet-base-v2`)
  - Persistent FAISS cosine-similarity index with paper-level filtering and balanced multi-paper retrieval
- **Dual LLM Support (`Local Ollama` + `Optional External API`)**:
  - **Local inference via Ollama** (no API key required): configurable models such as `qwen2.5:3b`, `llama3.2:3b`, `mistral`, `qwen2.5:7b`, `llama3.1:8b`
  - **Optional External OpenAI-compatible API**: configured securely via `.env` (`OPENAI_API_KEY`) or in-memory session override
- **Strict Citation Verification**:
  - Inline citations (`[Paper: filename.pdf, Page X, Section: Y]`) verified against real uploaded documents, page bounds, and retrieved chunks
  - Expandable **Retrieved Evidence & Full Page Inspector** separated from the AI answer
- **Dedicated Academic Modules**:
  - **Structured Summarizer** (9 fields across 4 styles: Short, Detailed, Technical, Beginner-friendly)
  - **Multi-Paper Comparison** (9-parameter comparison table + comparative synthesis + comparable Plotly metric charts)
  - **Evidence-Based Research Gap Analysis** (strictly separates author-stated limitations from AI-inferred gaps)
  - **Export**: PDF, TXT, and CSV exports across summaries, comparisons, gaps, and Q&A history
  - **Quantitative Evaluation**: Live Precision@K, Recall@K, MRR, Citation Correctness, Faithfulness, Relevance, and Latency

---

## Project Structure

```text
research_paper_assistant/
├── app.py                          # Dashboard overview & corpus analytics
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment configuration template
├── config/
│   └── settings.py                 # Typed Pydantic configuration & model recommendations
├── modules/
│   ├── pdf_processor.py            # PyMuPDF extraction, validation, section detection, OCR
│   ├── text_chunker.py             # Page- & section-aware overlapping chunker
│   ├── embedding_service.py        # Sentence Transformers wrapper
│   ├── vector_store.py             # Persistent FAISS IndexFlatIP store
│   ├── retriever.py                # Top-K & balanced multi-paper retrieval
│   ├── llm_service.py              # Ollama & OpenAI-compatible provider abstraction
│   ├── citation_manager.py         # Citation parsing & strict evidence verification
│   ├── rag_pipeline.py             # End-to-end grounded RAG orchestrator
│   ├── summarizer.py               # 9-part structured paper summarizer
│   ├── paper_comparator.py         # Multi-paper comparison matrix & synthesis
│   ├── research_gap_analyzer.py    # Explicit limitations vs AI-inferred gaps
│   ├── evaluator.py                # Live Precision@K, Recall@K, MRR, Faithfulness evaluator
│   ├── exporter.py                 # PDF (PyMuPDF), TXT, and CSV exporters
│   ├── database.py                 # SQLite persistence layer
│   └── ui_helpers.py               # Shared Streamlit state, ingestion & evidence inspector
├── pages/
│   ├── 1_Research_Library.py       # Upload, filter, reprocess, delete, semantic search
│   ├── 2_AI_Chat.py                # Conversational Q&A, history, evidence inspector
│   ├── 3_Paper_Summary.py          # Multi-style structured summarization
│   ├── 4_Paper_Comparison.py       # Multi-paper comparison & Plotly metric charts
│   ├── 5_Research_Gap_Analysis.py  # Evidence-based research gap analysis
│   └── 6_Model_Evaluation.py       # Live RAG evaluation & historical benchmarks
├── tests/                          # Pytest unit & integration test suite
├── data/
│   ├── uploads/                    # Stored uploaded PDFs
│   ├── vector_store/               # Persisted FAISS index & chunk metadata
│   ├── database/                   # SQLite database
│   └── eval_dataset.json           # Sample evaluation benchmark template
└── docs/
    ├── system_architecture.md
    └── evaluation_methodology.md
```

---

## Installation & Setup

### 1. Create Virtual Environment & Install Dependencies

**Windows (PowerShell):**
```powershell
cd research_paper_assistant
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
cd research_paper_assistant
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env`:
```powershell
Copy-Item .env.example .env
```
Edit `.env` if you want to change default models or configure an optional external API key. **Never commit `.env` to Git.**

### 3. Local AI Setup with Ollama (Recommended — Free & Private)

1. Download and install Ollama from [https://ollama.com/download](https://ollama.com/download).
2. Verify Ollama is running (`ollama serve`, or open the Ollama desktop app).
3. Pull a model matched to your hardware:
   - **8–16 GB RAM (CPU / Laptop):**
     ```bash
     ollama pull qwen2.5:3b
     # or
     ollama pull llama3.2:3b
     ```
   - **16–32 GB RAM or GPU:**
     ```bash
     ollama pull mistral
     # or
     ollama pull qwen2.5:7b
     ```
4. Ensure `OLLAMA_MODEL` in `.env` (or in the app sidebar) matches the pulled model tag.

### 4. Optional OCR Setup (Only Needed for Scanned/Image PDFs)

If you upload scanned PDFs without selectable text, install Tesseract OCR:
- **Windows:** Install from UB Mannheim Tesseract releases and set `TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe` in `.env` if not on `PATH`.
- **Ubuntu/Debian:** `sudo apt-get install tesseract-ocr`
- **macOS:** `brew install tesseract`

---

## Running the Application

```powershell
streamlit run app.py
```

Then open the URL shown in the terminal (default: `http://localhost:8501`).

---

## Running Tests

```powershell
pytest -v
```

---

## Troubleshooting

| Issue | Likely Cause | Fix |
| :--- | :--- | :--- |
| `Cannot connect to Ollama at http://localhost:11434` | Ollama service is not running | Launch Ollama desktop app or run `ollama serve` in a terminal. |
| `Ollama model '...' was not found` | Model not downloaded locally | Run `ollama pull qwen2.5:3b` (or your configured model tag). |
| `Failed to load SentenceTransformer model` | Offline first run before model cache | Ensure internet access on first run so Hugging Face downloads `all-MiniLM-L6-v2` (~90 MB), or switch to a cached local model path. |
| `scanned_no_text` warning on upload | PDF contains scanned images only | Install Tesseract OCR and reprocess the paper from the Research Library. |
| Embedding dimension mismatch error | Switched embedding model after indexing papers | Click **Reprocess** on your papers in the Research Library or clear `data/vector_store/` and reprocess. |
| External API returns 401/403 | Invalid or missing `OPENAI_API_KEY` | Verify `OPENAI_API_KEY` in `.env` or enter a valid session key in the sidebar. |


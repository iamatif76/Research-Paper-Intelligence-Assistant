# System Architecture — Research Paper Intelligence Assistant (RAG)

## 1. Architectural Overview

The **Research Paper Intelligence Assistant** follows a modular 4-tier architecture separating presentation, orchestration/AI business logic, retrieval/vector indexing, and persistent storage:

1. **Presentation Layer (`app.py`, `pages/*.py`)**:
   Multi-page Streamlit academic interface covering Dashboard Analytics, Research Library, Conversational AI Chat, Structured Summarization, Multi-Paper Comparison, Research Gap Analysis, and Quantitative Model Evaluation.
2. **Application & AI Service Layer (`modules/`)**:
   - `pdf_processor.py`: Validates PDF files (extension, size, `%PDF-` header, encryption), computes SHA-256 hashes for duplicate detection, extracts page-wise text and font-informed section headings with PyMuPDF (`fitz`), detects scanned PDFs, and supports optional Tesseract OCR fallback.
   - `text_chunker.py`: Splits pages into overlapping word-bounded chunks while preserving `doc_id`, `paper_title`, `filename`, `page_number`, and `section_heading`.
   - `llm_service.py`: Provider abstraction (`BaseLLMProvider`) supporting local inference via **Ollama** (`OllamaProvider`) and optional external OpenAI-compatible APIs (`OpenAICompatibleProvider`) configured via environment variables.
   - `citation_manager.py`: Parses inline citations (`[Paper: <filename>, Page <N>]`), verifies document existence, page bounds, and retrieval provenance, and removes/flags fabricated or unretrieved citations.
   - `rag_pipeline.py`, `summarizer.py`, `paper_comparator.py`, `research_gap_analyzer.py`: Domain workflows strictly grounded in retrieved document excerpts.
   - `exporter.py`: Renders structured reports into PDF (PyMuPDF Story), TXT, and CSV.
3. **Retrieval & Embedding Layer (`embedding_service.py`, `vector_store.py`, `retriever.py`)**:
   - Generates L2-normalized dense embeddings via Sentence Transformers (`all-MiniLM-L6-v2` default, configurable).
   - Stores vectors in a persistent FAISS `IndexFlatIP` index (`data/vector_store/faiss.index`) paired with JSON chunk metadata.
   - Supports global top-K search, paper-filtered search, and balanced per-document retrieval for multi-paper comparison and gap analysis.
4. **Persistence Layer (`database.py`)**:
   - SQLite database (`data/database/research_assistant.db`) storing document metadata, page-wise extracted text, chat sessions/messages with citations, cached summaries, and live evaluation runs.

## 2. Data Flow Diagram

```text
PDF Upload ──▶ PDFProcessor (PyMuPDF + Optional OCR) ──▶ SQLite (documents, pages)
                    │
                    ▼
               TextChunker (page & section aware)
                    │
                    ▼
        SentenceTransformerEmbeddingService ──▶ FAISS IndexFlatIP + Metadata JSON
                                                        ▲
User Query ──▶ Embed Query ──▶ Retriever ───────────────┘
                                  │
                                  ▼
                         Evidence Context ──▶ LLMService (Ollama / External API)
                                                        │
                                                        ▼
                                             CitationManager Verification ──▶ UI + SQLite History
```

## 3. Security & Reliability Design

- **Zero Hardcoded Secrets**: API keys are loaded exclusively from `.env` / environment variables or in-memory session fields (`type="password"`), masked in logs/UI (`Settings.mask_secret`).
- **Strict Grounding**: When retrieval returns no matching chunks or evidence is lacking, the pipeline refuses to extrapolate and informs the user.
- **No Fabricated Citations**: Every citation is validated against SQLite page counts and the retrieved chunk list before presentation.


"""Shared Streamlit UI state, service wiring, sidebar configuration, and document ingestion helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from config.settings import (
    RECOMMENDED_EMBEDDING_MODELS,
    RECOMMENDED_OLLAMA_MODELS,
    Settings,
    configure_logging,
    get_settings,
)
from modules.citation_manager import CitationManager
from modules.database import DatabaseManager
from modules.embedding_service import (
    EmbeddingServiceError,
    SentenceTransformerEmbeddingService,
)
from modules.evaluator import RAGEvaluator
from modules.llm_service import BaseLLMProvider, LLMService, OllamaProvider
from modules.paper_comparator import PaperComparator
from modules.pdf_processor import PDFProcessor, PDFValidationError
from modules.rag_pipeline import RAGPipeline
from modules.research_gap_analyzer import ResearchGapAnalyzer
from modules.retriever import Retriever
from modules.summarizer import PaperSummarizer
from modules.text_chunker import TextChunker
from modules.vector_store import FAISSVectorStore, VectorStoreError


ACADEMIC_CSS = """
<style>
    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
    }
    .academic-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        color: #f8fafc;
        padding: 1.35rem 1.6rem;
        border-radius: 10px;
        margin-bottom: 1.25rem;
        border-left: 5px solid #38bdf8;
    }
    .academic-header h1, .academic-header h2 {
        color: #ffffff;
        margin: 0 0 0.35rem 0;
        font-size: 1.55rem;
    }
    .academic-header p {
        color: #cbd5e1;
        margin: 0;
        font-size: 0.95rem;
    }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.9rem 1rem;
    }
    .citation-badge {
        display: inline-block;
        background-color: #eff6ff;
        color: #1e40af;
        border: 1px solid #bfdbfe;
        border-radius: 6px;
        padding: 0.15rem 0.5rem;
        font-size: 0.82rem;
        margin: 0.15rem 0.25rem 0.15rem 0;
    }
    .warning-badge {
        display: inline-block;
        background-color: #fef3c7;
        color: #92400e;
        border: 1px solid #fde68a;
        border-radius: 6px;
        padding: 0.15rem 0.5rem;
        font-size: 0.82rem;
        margin: 0.15rem 0.25rem 0.15rem 0;
    }
</style>
"""


def inject_academic_style() -> None:
    st.markdown(ACADEMIC_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_core_services(embedding_model_name: str | None = None) -> dict[str, Any]:
    """Initialize and cache database, vector store, embedding model, and pipeline services."""
    configure_logging()
    settings = get_settings()
    emb_name = embedding_model_name or settings.embedding_model

    db = DatabaseManager(settings.database_path)
    vector_store = FAISSVectorStore(settings.vector_store_dir)
    embedding_service = SentenceTransformerEmbeddingService(model_name=emb_name)
    pdf_processor = PDFProcessor(
        max_upload_size_mb=settings.max_upload_size_mb,
        enable_ocr_fallback=settings.enable_ocr_fallback,
        tesseract_cmd=settings.tesseract_cmd,
    )
    chunker = TextChunker(
        chunk_size_words=settings.chunk_size_words,
        chunk_overlap_words=settings.chunk_overlap_words,
    )
    citation_manager = CitationManager()
    llm_service = LLMService(settings)
    retriever = Retriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
        default_top_k=settings.top_k_retrieval,
        min_similarity_score=settings.min_similarity_score,
    )
    rag_pipeline = RAGPipeline(
        retriever=retriever,
        llm_service=llm_service,
        citation_manager=citation_manager,
        database=db,
    )
    summarizer = PaperSummarizer(
        retriever=retriever,
        llm_service=llm_service,
        citation_manager=citation_manager,
        database=db,
    )
    comparator = PaperComparator(
        retriever=retriever,
        llm_service=llm_service,
        citation_manager=citation_manager,
        database=db,
    )
    gap_analyzer = ResearchGapAnalyzer(
        retriever=retriever,
        llm_service=llm_service,
        citation_manager=citation_manager,
        database=db,
    )
    evaluator = RAGEvaluator(
        retriever=retriever,
        rag_pipeline=rag_pipeline,
        embedding_service=embedding_service,
        database=db,
    )

    return {
        "settings": settings,
        "db": db,
        "vector_store": vector_store,
        "embedding_service": embedding_service,
        "pdf_processor": pdf_processor,
        "chunker": chunker,
        "citation_manager": citation_manager,
        "llm_service": llm_service,
        "retriever": retriever,
        "rag_pipeline": rag_pipeline,
        "summarizer": summarizer,
        "comparator": comparator,
        "gap_analyzer": gap_analyzer,
        "evaluator": evaluator,
    }


def init_session_defaults(settings: Settings) -> None:
    """Initialize sidebar model and retrieval preferences in session state."""
    defaults = {
        "llm_provider": settings.llm_provider,
        "ollama_base_url": settings.ollama_base_url,
        "ollama_model": settings.ollama_model,
        "openai_base_url": settings.openai_base_url,
        "openai_model": settings.openai_model,
        "session_openai_api_key": "",
        "embedding_model": settings.embedding_model,
        "top_k": settings.top_k_retrieval,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def get_active_llm_provider(services: dict[str, Any]) -> BaseLLMProvider:
    """Build the currently selected LLM provider from session state + environment fallback."""
    settings: Settings = services["settings"]
    llm_service: LLMService = services["llm_service"]
    init_session_defaults(settings)

    session_key = st.session_state.get("session_openai_api_key", "").strip()
    effective_key = session_key if session_key else settings.openai_api_key

    return llm_service.build_provider(
        provider=st.session_state["llm_provider"],
        ollama_base_url=st.session_state["ollama_base_url"],
        ollama_model=st.session_state["ollama_model"],
        openai_api_key=effective_key,
        openai_base_url=st.session_state["openai_base_url"],
        openai_model=st.session_state["openai_model"],
    )


def render_sidebar_settings(services: dict[str, Any]) -> BaseLLMProvider:
    """Render AI model, embedding, and retrieval controls in the Streamlit sidebar."""
    settings: Settings = services["settings"]
    init_session_defaults(settings)

    with st.sidebar:
        st.markdown("### AI & Retrieval Settings")
        provider_choice = st.radio(
            "LLM Provider",
            options=["ollama", "openai_compatible"],
            format_func=lambda x: (
                "Local Ollama (No API Key)" if x == "ollama" else "External API (Env / Session Key)"
            ),
            index=0 if st.session_state["llm_provider"] == "ollama" else 1,
        )
        st.session_state["llm_provider"] = provider_choice

        if provider_choice == "ollama":
            st.session_state["ollama_base_url"] = st.text_input(
                "Ollama URL",
                value=st.session_state["ollama_base_url"],
            )
            suggested = [m["model"] for m in RECOMMENDED_OLLAMA_MODELS]
            # Check locally installed Ollama models on demand
            detected_models: list[str] = []
            try:
                probe = OllamaProvider(
                    base_url=st.session_state["ollama_base_url"],
                    model=st.session_state["ollama_model"],
                )
                detected_models = [
                    m.get("name", "") for m in probe.list_local_models() if m.get("name")
                ]
            except Exception:
                detected_models = []

            model_options = list(dict.fromkeys(detected_models + suggested + ["Custom..."]))
            current_model = st.session_state["ollama_model"]
            default_idx = (
                model_options.index(current_model)
                if current_model in model_options
                else len(model_options) - 1
            )
            selected = st.selectbox("Ollama Model", options=model_options, index=default_idx)
            if selected == "Custom...":
                st.session_state["ollama_model"] = st.text_input(
                    "Custom Ollama Model Tag", value=current_model
                )
            else:
                st.session_state["ollama_model"] = selected
        else:
            st.session_state["openai_base_url"] = st.text_input(
                "API Base URL", value=st.session_state["openai_base_url"]
            )
            st.session_state["openai_model"] = st.text_input(
                "Model Name", value=st.session_state["openai_model"]
            )
            env_key_status = Settings.mask_secret(settings.openai_api_key)
            st.caption(f"Env Key (`OPENAI_API_KEY`): `{env_key_status}`")
            st.session_state["session_openai_api_key"] = st.text_input(
                "Optional Session API Key Override",
                value=st.session_state["session_openai_api_key"],
                type="password",
                help="Stored only in memory for this session; never written to disk or logs.",
            )

        active_provider = get_active_llm_provider(services)
        ok, status_msg = active_provider.health_check()
        if ok:
            st.success(status_msg)
        else:
            st.warning(status_msg)

        st.divider()
        st.markdown("### Retrieval Controls")
        emb_options = [m["model"] for m in RECOMMENDED_EMBEDDING_MODELS]
        cur_emb = st.session_state["embedding_model"]
        if cur_emb not in emb_options:
            emb_options.append(cur_emb)
        chosen_emb = st.selectbox(
            "Embedding Model",
            options=emb_options,
            index=emb_options.index(cur_emb),
        )
        st.session_state["embedding_model"] = chosen_emb
        st.session_state["top_k"] = st.slider(
            "Top-K Retrieved Chunks", min_value=2, max_value=15, value=int(st.session_state["top_k"])
        )

    return active_provider


def ingest_pdf_bytes(
    file_bytes: bytes,
    filename: str,
    services: dict[str, Any],
) -> tuple[bool, str, dict[str, Any] | None]:
    """Validate, extract, chunk, embed, and store a single PDF file."""
    settings: Settings = services["settings"]
    db: DatabaseManager = services["db"]
    pdf_processor: PDFProcessor = services["pdf_processor"]
    chunker: TextChunker = services["chunker"]
    emb_service: SentenceTransformerEmbeddingService = services["embedding_service"]
    vector_store: FAISSVectorStore = services["vector_store"]

    try:
        processed = pdf_processor.process_bytes(file_bytes, filename)
    except PDFValidationError as exc:
        return False, str(exc), None
    except Exception as exc:
        return False, f"Unexpected PDF processing error for '{filename}': {exc}", None

    existing = db.get_document_by_hash(processed.file_hash)
    if existing:
        return (
            False,
            f"Duplicate detected: '{filename}' matches already uploaded '{existing['filename']}' (Title: {existing['title']}).",
            existing,
        )

    dest_path = settings.uploads_dir / f"{processed.doc_id}_{processed.filename}"
    dest_path.write_bytes(file_bytes)

    db.insert_document(
        doc_id=processed.doc_id,
        filename=processed.filename,
        title=processed.title,
        authors=processed.authors,
        publication_year=processed.publication_year,
        page_count=processed.page_count,
        file_hash=processed.file_hash,
        file_size_bytes=processed.file_size_bytes,
        file_path=str(dest_path),
        status=processed.status,
        is_scanned=processed.is_scanned,
        ocr_used=processed.ocr_used,
        error_message=processed.error_message,
        keywords=processed.keywords,
        metadata=processed.metadata,
    )
    db.insert_pages(
        processed.doc_id,
        [
            {"page_number": p.page_number, "text": p.text, "sections": p.sections}
            for p in processed.pages
        ],
    )

    if processed.status == "scanned_no_text":
        return (
            False,
            f"'{processed.filename}' appears to be a scanned PDF with no extractable text. {processed.error_message}",
            db.get_document(processed.doc_id),
        )

    chunks = chunker.chunk_document(
        doc_id=processed.doc_id,
        paper_title=processed.title,
        filename=processed.filename,
        pages=processed.pages,
    )
    if not chunks:
        db.update_document_status(
            processed.doc_id,
            "error",
            error_message="No text chunks could be created from extracted pages.",
        )
        return False, f"No text chunks could be created from '{processed.filename}'.", None

    try:
        vectors = emb_service.embed_texts([c.text for c in chunks])
        vector_store.add_chunks(chunks, vectors)
    except (EmbeddingServiceError, VectorStoreError) as exc:
        db.update_document_status(processed.doc_id, "error", error_message=str(exc))
        return False, f"Indexing failed for '{processed.filename}': {exc}", None

    ocr_note = " (via Tesseract OCR)" if processed.ocr_used else ""
    return (
        True,
        f"Processed '{processed.filename}'{ocr_note}: {processed.page_count} pages, {len(chunks)} chunks indexed.",
        db.get_document(processed.doc_id),
    )


def reprocess_document(doc_id: str, services: dict[str, Any]) -> tuple[bool, str]:
    """Re-extract pages, re-chunk, and re-index an existing PDF from disk."""
    db: DatabaseManager = services["db"]
    pdf_processor: PDFProcessor = services["pdf_processor"]
    chunker: TextChunker = services["chunker"]
    emb_service: SentenceTransformerEmbeddingService = services["embedding_service"]
    vector_store: FAISSVectorStore = services["vector_store"]

    doc = db.get_document(doc_id)
    if not doc:
        return False, f"Document '{doc_id}' not found."
    file_path = Path(doc["file_path"])
    if not file_path.exists():
        return False, f"Original PDF file is missing on disk: {file_path}"

    try:
        processed = pdf_processor.process_bytes(
            file_path.read_bytes(), doc["filename"], doc_id=doc_id
        )
        db.insert_pages(
            doc_id,
            [
                {"page_number": p.page_number, "text": p.text, "sections": p.sections}
                for p in processed.pages
            ],
        )
        vector_store.delete_document(doc_id)
        if processed.status == "scanned_no_text":
            db.update_document_status(
                doc_id,
                "scanned_no_text",
                error_message=processed.error_message,
                is_scanned=True,
                ocr_used=False,
            )
            return False, processed.error_message

        chunks = chunker.chunk_document(
            doc_id=doc_id,
            paper_title=processed.title,
            filename=processed.filename,
            pages=processed.pages,
        )
        vectors = emb_service.embed_texts([c.text for c in chunks])
        vector_store.add_chunks(chunks, vectors)
        db.update_document_status(
            doc_id,
            "processed",
            error_message="",
            page_count=processed.page_count,
            is_scanned=processed.is_scanned,
            ocr_used=processed.ocr_used,
        )
        return True, f"Reprocessed '{doc['filename']}': {len(chunks)} chunks indexed."
    except Exception as exc:
        db.update_document_status(doc_id, "error", error_message=str(exc))
        return False, f"Reprocess failed: {exc}"


def render_evidence_inspector(
    retrieved_chunks: list[dict[str, Any]],
    verified_citations: list[dict[str, Any]] | None = None,
    db: DatabaseManager | None = None,
) -> None:
    """Render expandable retrieved excerpts and verified citation details separately from the answer."""
    if verified_citations:
        st.markdown("**Verified Source Citations**")
        badges_html = "".join(
            f'<span class="citation-badge">Paper: {c.get("filename", c.get("cited_paper"))} | Page {c.get("page_number")}'
            + (f' | {c["section_heading"]}' if c.get("section_heading") else "")
            + "</span>"
            for c in verified_citations
        )
        st.markdown(badges_html, unsafe_allow_html=True)

    if retrieved_chunks:
        with st.expander(f"Inspect Retrieved Evidence ({len(retrieved_chunks)} chunks)", expanded=False):
            for idx, chunk in enumerate(retrieved_chunks, start=1):
                st.markdown(
                    f"**[{idx}] {chunk.get('paper_title', '')}** (`{chunk.get('filename', '')}`) — "
                    f"Page **{chunk.get('page_number')}** | Section: *{chunk.get('section_heading') or 'Unspecified'}* "
                    f"| Similarity: `{chunk.get('score', 0.0):.4f}`"
                )
                st.text(chunk.get("text", ""))
                if db is not None and chunk.get("doc_id") and chunk.get("page_number"):
                    if st.toggle(
                        f"Show full page {chunk['page_number']} of {chunk.get('filename')}",
                        key=f"fullpage_{chunk.get('chunk_id')}_{idx}",
                    ):
                        full_text = db.get_page_text(
                            chunk["doc_id"], int(chunk["page_number"])
                        )
                        st.caption(full_text or "Page text unavailable.")
                st.divider()


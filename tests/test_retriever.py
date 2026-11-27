"""Tests for FAISS vector store persistence, filtering, deletion, and semantic retrieval."""

from __future__ import annotations

from pathlib import Path

from modules.pdf_processor import PDFProcessor
from modules.retriever import Retriever
from modules.text_chunker import TextChunker
from modules.vector_store import FAISSVectorStore
from tests.conftest import DeterministicEmbeddingService


def test_faiss_store_add_search_filter_and_delete(
    tmp_path: Path,
    sample_paper_a_bytes: bytes,
    sample_paper_b_bytes: bytes,
) -> None:
    proc = PDFProcessor(enable_ocr_fallback=False)
    doc_a = proc.process_bytes(sample_paper_a_bytes, "paper_a.pdf", doc_id="doc_a")
    doc_b = proc.process_bytes(sample_paper_b_bytes, "paper_b.pdf", doc_id="doc_b")

    chunker = TextChunker(chunk_size_words=60, chunk_overlap_words=10)
    chunks_a = chunker.chunk_document(
        doc_id=doc_a.doc_id, paper_title=doc_a.title, filename=doc_a.filename, pages=doc_a.pages
    )
    chunks_b = chunker.chunk_document(
        doc_id=doc_b.doc_id, paper_title=doc_b.title, filename=doc_b.filename, pages=doc_b.pages
    )

    emb = DeterministicEmbeddingService()
    store = FAISSVectorStore(tmp_path / "vec_store")
    store.add_chunks(chunks_a, emb.embed_texts([c.text for c in chunks_a]))
    store.add_chunks(chunks_b, emb.embed_texts([c.text for c in chunks_b]))
    assert store.count() == len(chunks_a) + len(chunks_b)

    retriever = Retriever(emb, store, default_top_k=4, min_similarity_score=-1.0)

    # Filter to paper_b only
    hits_b = retriever.retrieve("BioGraphSum PubMed-Sum ROUGE-L", doc_ids=["doc_b"], top_k=3)
    assert hits_b
    assert all(h.doc_id == "doc_b" for h in hits_b)

    # Balanced retrieval across both papers
    balanced = retriever.retrieve_balanced_across_docs(
        "methodology dataset results", doc_ids=["doc_a", "doc_b"], chunks_per_doc=1, min_score=-1.0
    )
    assert {h.doc_id for h in balanced} == {"doc_a", "doc_b"}

    # Reload from disk and verify persistence
    reloaded = FAISSVectorStore(tmp_path / "vec_store")
    assert reloaded.count() == store.count()

    # Delete doc_a and verify only doc_b remains
    removed = reloaded.delete_document("doc_a")
    assert removed == len(chunks_a)
    assert reloaded.count() == len(chunks_b)
    assert reloaded.get_document_chunks("doc_a") == []


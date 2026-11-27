"""Page 1: Research Library — Upload, Semantic Search, Metadata Inspection, Reprocess & Delete."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from modules.ui_helpers import (
    get_core_services,
    ingest_pdf_bytes,
    inject_academic_style,
    reprocess_document,
    render_sidebar_settings,
)

st.set_page_config(page_title="Research Library", page_icon="📁", layout="wide")
inject_academic_style()
services = get_core_services(st.session_state.get("embedding_model"))
render_sidebar_settings(services)

db = services["db"]
vector_store = services["vector_store"]
retriever = services["retriever"]

st.markdown(
    """
    <div class="academic-header">
        <h2>Research Library & Semantic Search</h2>
        <p>Manage uploaded research papers, run semantic excerpt search across selected papers, and inspect page-level extractions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_manage, tab_search = st.tabs(["Upload & Manage Papers", "Semantic Excerpt Search"])

with tab_manage:
    uploaded = st.file_uploader(
        "Upload Research Papers (PDF)",
        type=["pdf"],
        accept_multiple_files=True,
        key="library_uploader",
    )
    if uploaded and st.button("Upload and Process Selected PDFs", type="primary"):
        prog = st.progress(0)
        for idx, file in enumerate(uploaded, start=1):
            ok, msg, _ = ingest_pdf_bytes(file.getvalue(), file.name, services)
            if ok:
                st.success(msg)
            else:
                st.warning(msg)
            prog.progress(idx / len(uploaded))
        st.rerun()

    docs = db.list_documents()
    st.markdown(f"### Uploaded Papers ({len(docs)})")

    f1, f2 = st.columns([2, 1])
    search_filter = f1.text_input("Filter by title, filename, author, or keyword", "")
    status_filter = f2.selectbox(
        "Filter by status", ["All", "processed", "scanned_no_text", "error"]
    )

    filtered_docs = []
    q_low = search_filter.strip().lower()
    for d in docs:
        if status_filter != "All" and d["status"] != status_filter:
            continue
        if q_low:
            haystack = " ".join(
                [
                    d["title"],
                    d["filename"],
                    d.get("authors", ""),
                    " ".join(d.get("keywords", [])),
                ]
            ).lower()
            if q_low not in haystack:
                continue
        filtered_docs.append(d)

    if not filtered_docs:
        st.info("No documents match the current filter.")
    else:
        for doc in filtered_docs:
            chunk_count = len(vector_store.get_document_chunks(doc["doc_id"]))
            status_badge = (
                "Processed"
                if doc["status"] == "processed"
                else f"Issue: {doc['status']}"
            )
            with st.expander(
                f"{doc['title']}  —  `{doc['filename']}` | {doc['page_count']} pages | {chunk_count} chunks | {status_badge}",
                expanded=False,
            ):
                m1, m2, m3, m4 = st.columns(4)
                m1.write(f"**Document ID:** `{doc['doc_id']}`")
                m2.write(f"**Authors:** {doc.get('authors') or 'Not in PDF metadata'}")
                m3.write(f"**Year:** {doc.get('publication_year') or 'Unknown'}")
                m4.write(
                    f"**Size:** {doc['file_size_bytes'] / 1024:.1f} KB | **OCR Used:** {'Yes' if doc['ocr_used'] else 'No'}"
                )

                if doc.get("keywords"):
                    st.write("**Extracted Keywords:** " + ", ".join(doc["keywords"]))
                if doc.get("error_message"):
                    st.warning(doc["error_message"])

                btn_c1, btn_c2, btn_c3 = st.columns([1, 1, 4])
                if btn_c1.button("Reprocess", key=f"reproc_{doc['doc_id']}"):
                    with st.spinner("Reprocessing PDF and rebuilding embeddings..."):
                        ok, msg = reprocess_document(doc["doc_id"], services)
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

                if btn_c2.button("Delete Paper", key=f"del_{doc['doc_id']}"):
                    vector_store.delete_document(doc["doc_id"])
                    file_path = Path(doc["file_path"])
                    if file_path.exists():
                        file_path.unlink(missing_ok=True)
                    db.delete_document(doc["doc_id"])
                    st.success(f"Deleted '{doc['filename']}' from library and vector index.")
                    st.rerun()

                pages = db.get_document_pages(doc["doc_id"])
                if pages:
                    page_nums = [p["page_number"] for p in pages]
                    sel_page = st.selectbox(
                        "Inspect Extracted Page Text",
                        options=page_nums,
                        key=f"page_sel_{doc['doc_id']}",
                    )
                    page_obj = next(p for p in pages if p["page_number"] == sel_page)
                    if page_obj.get("sections"):
                        st.caption("Detected Sections: " + " | ".join(page_obj["sections"]))
                    st.text_area(
                        f"Page {sel_page} Text",
                        value=page_obj["text"],
                        height=220,
                        key=f"page_txt_{doc['doc_id']}_{sel_page}",
                    )

with tab_search:
    processed = db.list_documents(status="processed")
    if not processed:
        st.info("Upload and process at least one PDF paper to run semantic search.")
    else:
        doc_map = {f"{d['title']} ({d['filename']})": d["doc_id"] for d in processed}
        selected_labels = st.multiselect(
            "Filter search to specific papers (leave empty to search all)",
            options=list(doc_map.keys()),
        )
        selected_ids = [doc_map[lbl] for lbl in selected_labels] if selected_labels else None

        query = st.text_input(
            "Semantic Search Query",
            placeholder="e.g., transformer attention mechanism, evaluation dataset, ablation study limitations",
        )
        top_k = st.slider("Number of search results", 1, 20, int(st.session_state.get("top_k", 6)))

        if st.button("Search Papers", type="primary") and query.strip():
            with st.spinner("Encoding query and searching FAISS index..."):
                hits = retriever.retrieve(
                    query, top_k=top_k, doc_ids=selected_ids, min_score=0.0
                )
            if not hits:
                st.warning("No matching chunks found.")
            else:
                for rank, hit in enumerate(hits, start=1):
                    with st.container(border=True):
                        st.markdown(
                            f"**#{rank} — {hit.paper_title}** (`{hit.filename}`) | "
                            f"**Page {hit.page_number}** | Section: *{hit.section_heading or 'Unspecified'}* | "
                            f"Cosine Score: `{hit.score:.4f}`"
                        )
                        st.write(hit.text)


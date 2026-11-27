"""Main Streamlit entry point: Dashboard Overview & Quick Paper Ingestion."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from modules.ui_helpers import (
    get_core_services,
    ingest_pdf_bytes,
    inject_academic_style,
    render_sidebar_settings,
)

st.set_page_config(
    page_title="Research Paper Intelligence Assistant (RAG)",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_academic_style()
services = get_core_services(st.session_state.get("embedding_model"))
active_provider = render_sidebar_settings(services)

db = services["db"]
vector_store = services["vector_store"]
pdf_processor = services["pdf_processor"]

st.markdown(
    """
    <div class="academic-header">
        <h1>Research Paper Intelligence Assistant (RAG)</h1>
        <p>Evidence-grounded academic reading, semantic search, multi-paper comparison, citation verification, and research gap analysis.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

docs = db.list_documents()
processed_docs = [d for d in docs if d["status"] == "processed"]
sessions = db.list_chat_sessions()
eval_runs = db.list_evaluation_runs()
total_pages = sum(int(d["page_count"]) for d in processed_docs)
total_chunks = vector_store.count()

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Uploaded Papers", len(docs))
col2.metric("Indexed Papers", len(processed_docs))
col3.metric("Total Pages", total_pages)
col4.metric("Vector Chunks", total_chunks)
col5.metric("Saved Q&A Sessions", len(sessions))

# Quick system readiness bar
ocr_ok, ocr_msg = pdf_processor.is_ocr_available()
llm_ok, llm_msg = active_provider.health_check()
status_c1, status_c2 = st.columns(2)
with status_c1:
    st.info(f"**Active AI Model:** `{active_provider.provider_name}` / `{active_provider.model_name}` — {'Ready' if llm_ok else llm_msg}")
with status_c2:
    st.info(
        f"**OCR Fallback (Tesseract):** {'Available (' + ocr_msg + ')' if ocr_ok else 'Not installed (text-based PDFs work normally; install Tesseract for scanned PDFs)'}"
    )

st.subheader("Quick Upload Research Papers (PDF)")
uploaded_files = st.file_uploader(
    "Upload one or more academic papers in PDF format",
    type=["pdf"],
    accept_multiple_files=True,
    key="dashboard_uploader",
)

if uploaded_files:
    if st.button("Process & Index Uploaded PDFs", type="primary"):
        progress = st.progress(0)
        for idx, up_file in enumerate(uploaded_files, start=1):
            ok, msg, _ = ingest_pdf_bytes(up_file.getvalue(), up_file.name, services)
            if ok:
                st.success(msg)
            else:
                st.warning(msg)
            progress.progress(idx / len(uploaded_files))
        st.rerun()

st.divider()
st.subheader("Research Corpus Analytics")

if not processed_docs:
    st.info(
        "Upload at least one research paper to view corpus analytics, or navigate using the sidebar to explore modules."
    )
else:
    chart_col1, chart_col2 = st.columns(2)

    # 1. Pages & Indexed Chunks per Paper
    with chart_col1:
        paper_stats = [
            {
                "Paper": (d["title"][:32] + "...") if len(d["title"]) > 32 else d["title"],
                "Pages": int(d["page_count"]),
                "Chunks": len(vector_store.get_document_chunks(d["doc_id"])),
            }
            for d in processed_docs
        ]
        df_stats = pd.DataFrame(paper_stats)
        fig_pages = px.bar(
            df_stats,
            x="Paper",
            y=["Pages", "Chunks"],
            barmode="group",
            title="Pages and Indexed Chunks per Paper",
        )
        fig_pages.update_layout(height=350, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_pages, use_container_width=True)

    # 2. Keyword frequency across papers
    with chart_col2:
        kw_counts: dict[str, int] = {}
        for d in processed_docs:
            for kw in d.get("keywords", []):
                kw_counts[kw] = kw_counts.get(kw, 0) + 1
        if kw_counts:
            df_kw = pd.DataFrame(
                sorted(kw_counts.items(), key=lambda x: x[1], reverse=True)[:15],
                columns=["Keyword", "Paper Count"],
            )
            fig_kw = px.bar(
                df_kw,
                x="Paper Count",
                y="Keyword",
                orientation="h",
                title="Top Extracted Keywords Across Uploaded Papers",
            )
            fig_kw.update_layout(
                height=350,
                yaxis={"categoryorder": "total ascending"},
                margin=dict(l=20, r=20, t=45, b=20),
            )
            st.plotly_chart(fig_kw, use_container_width=True)
        else:
            st.info("No keyword metadata extracted yet.")

    # 3. Publication year distribution (only when real year metadata is available)
    years = [
        int(d["publication_year"])
        for d in processed_docs
        if d.get("publication_year") is not None
    ]
    if years:
        year_series = pd.Series(years).value_counts().sort_index()
        df_years = pd.DataFrame(
            {"Publication Year": year_series.index.astype(str), "Papers": year_series.values}
        )
        fig_years = px.bar(
            df_years,
            x="Publication Year",
            y="Papers",
            title="Publication Year Distribution (from PDF Metadata / First Page)",
        )
        fig_years.update_layout(height=300, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_years, use_container_width=True)

st.divider()
st.subheader("Module Navigation Guide")
g1, g2, g3 = st.columns(3)
with g1:
    st.markdown(
        "**1. Research Library**\n"
        "Upload PDFs, inspect extracted pages & section headings, search/filter papers, reprocess, or delete."
    )
    st.markdown(
        "**2. AI Chat**\n"
        "Ask multi-paper questions with follow-up context, verified page citations, and evidence inspection."
    )
with g2:
    st.markdown(
        "**3. Paper Summary**\n"
        "Generate Short, Detailed, Technical, or Beginner-friendly 9-part structured summaries & export to PDF/TXT."
    )
    st.markdown(
        "**4. Paper Comparison**\n"
        "Compare 2+ papers side by side across 9 parameters, synthesize differences, and export CSV/TXT."
    )
with g3:
    st.markdown(
        "**5. Research Gap Analysis**\n"
        "Separate author-stated limitations from AI-inferred cross-paper gaps with citations & PDF/TXT export."
    )
    st.markdown(
        "**6. Model Evaluation**\n"
        "Measure real Precision@K, Recall@K, MRR, Citation Correctness, Faithfulness, and Latency."
    )


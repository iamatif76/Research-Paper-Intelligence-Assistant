"""Page 3: Dedicated Research Paper Summarization Module with Export."""

from __future__ import annotations

import streamlit as st

from modules.exporter import export_summary_pdf, export_summary_txt
from modules.llm_service import LLMServiceError
from modules.summarizer import SUMMARY_FIELDS, SUMMARY_STYLES
from modules.ui_helpers import (
    get_active_llm_provider,
    get_core_services,
    inject_academic_style,
    render_evidence_inspector,
    render_sidebar_settings,
)

st.set_page_config(page_title="Paper Summarization", page_icon="📝", layout="wide")
inject_academic_style()
services = get_core_services(st.session_state.get("embedding_model"))
render_sidebar_settings(services)

db = services["db"]
summarizer = services["summarizer"]

st.markdown(
    """
    <div class="academic-header">
        <h2>Structured Research Paper Summarizer</h2>
        <p>Generate citation-backed academic summaries across 9 structured dimensions in 4 adjustable styles.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

processed_docs = db.list_documents(status="processed")
if not processed_docs:
    st.warning("No processed PDFs available. Upload a paper first.")
    st.stop()

doc_map = {f"{d['title']} ({d['filename']})": d["doc_id"] for d in processed_docs}
c1, c2 = st.columns([2, 1])
selected_label = c1.selectbox("Select Research Paper", options=list(doc_map.keys()))
selected_doc_id = doc_map[selected_label]
style = c2.selectbox("Summary Style", options=list(SUMMARY_STYLES.keys()), index=1)

if st.button("Generate Structured Summary", type="primary"):
    with st.spinner(f"Generating '{style}' summary with citation verification..."):
        try:
            res = summarizer.summarize_paper(
                selected_doc_id,
                style=style,
                provider_override=get_active_llm_provider(services),
            )
            st.session_state["last_summary_result"] = res
        except LLMServiceError as exc:
            st.error(f"AI Model Error: {exc}")
        except Exception as exc:
            st.error(f"Summarization failed: {exc}")

summary_res = st.session_state.get("last_summary_result")
if summary_res and summary_res.doc_id == selected_doc_id and summary_res.style == style:
    st.success(
        f"Summary generated using `{summary_res.model_used}` in {summary_res.latency_sec}s "
        f"({len(summary_res.verification.verified_citations)} verified citations)."
    )

    dl1, dl2, _ = st.columns([1, 1, 4])
    dl1.download_button(
        "Export Summary (PDF)",
        data=export_summary_pdf(summary_res),
        file_name=f"summary_{summary_res.doc_id}.pdf",
        mime="application/pdf",
    )
    dl2.download_button(
        "Export Summary (TXT)",
        data=export_summary_txt(summary_res),
        file_name=f"summary_{summary_res.doc_id}.txt",
        mime="text/plain",
    )

    for key, label in SUMMARY_FIELDS:
        with st.container(border=True):
            st.markdown(f"### {label}")
            st.markdown(summary_res.sections.get(key, "Not reported."))

    render_evidence_inspector(
        [c.to_dict() for c in summary_res.evidence_chunks],
        [c.to_dict() for c in summary_res.verification.verified_citations],
        db=db,
    )
else:
    cached = db.get_latest_summary(selected_doc_id, style)
    if cached:
        st.info(f"Showing previously saved '{style}' summary from {cached['created_at']}.")
        for key, label in SUMMARY_FIELDS:
            with st.container(border=True):
                st.markdown(f"### {label}")
                st.markdown(cached["summary"].get(key, "Not reported."))


"""Page 4: Multi-Paper Comparison Table, Plotly Metric Visualization & CSV/TXT Export."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from modules.exporter import export_comparison_csv, export_comparison_txt
from modules.llm_service import LLMServiceError
from modules.ui_helpers import (
    get_active_llm_provider,
    get_core_services,
    inject_academic_style,
    render_evidence_inspector,
    render_sidebar_settings,
)

st.set_page_config(page_title="Paper Comparison", page_icon="⚖️", layout="wide")
inject_academic_style()
services = get_core_services(st.session_state.get("embedding_model"))
render_sidebar_settings(services)

db = services["db"]
comparator = services["comparator"]

st.markdown(
    """
    <div class="academic-header">
        <h2>Multi-Paper Comparison Module</h2>
        <p>Compare 2 or more papers across 9 structured research parameters with verified page citations.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

processed_docs = db.list_documents(status="processed")
if len(processed_docs) < 2:
    st.warning("Upload and process at least 2 research papers to run a comparison.")
    st.stop()

doc_map = {f"{d['title']} ({d['filename']})": d["doc_id"] for d in processed_docs}
default_sel = list(doc_map.keys())[: min(3, len(doc_map))]
selected_labels = st.multiselect(
    "Select 2 or more papers to compare",
    options=list(doc_map.keys()),
    default=default_sel,
)
selected_ids = [doc_map[lbl] for lbl in selected_labels]

if st.button("Compare Selected Papers", type="primary", disabled=len(selected_ids) < 2):
    with st.spinner("Extracting parameters across selected papers and verifying citations..."):
        try:
            comp_res = comparator.compare_papers(
                selected_ids,
                provider_override=get_active_llm_provider(services),
            )
            st.session_state["last_comparison_result"] = comp_res
        except LLMServiceError as exc:
            st.error(f"AI Model Error: {exc}")
        except Exception as exc:
            st.error(f"Comparison failed: {exc}")

comp_res = st.session_state.get("last_comparison_result")
if comp_res:
    st.success(
        f"Comparison completed in {comp_res.latency_sec}s using `{comp_res.model_used}` "
        f"({len(comp_res.verification.verified_citations)} verified citations in narrative)."
    )

    dl1, dl2, _ = st.columns([1, 1, 4])
    dl1.download_button(
        "Export Table (CSV)",
        data=export_comparison_csv(comp_res.comparison_df),
        file_name="paper_comparison.csv",
        mime="text/csv",
    )
    dl2.download_button(
        "Export Full Report (TXT)",
        data=export_comparison_txt(comp_res),
        file_name="paper_comparison_report.txt",
        mime="text/plain",
    )

    st.subheader("Structured Comparison Table")
    st.dataframe(comp_res.comparison_df, use_container_width=True, hide_index=True)

    st.subheader("AI Comparative Synthesis")
    st.markdown(comp_res.narrative_summary)

    # Visualization only if comparable numeric evaluation metrics were actually reported
    if comp_res.reported_metrics:
        st.subheader("Reported Evaluation Metrics Visualization")
        df_m = pd.DataFrame(comp_res.reported_metrics)
        # Only plot metrics that share a metric name or show grouped chart with units
        metric_counts = df_m["metric"].value_counts()
        comparable_metrics = metric_counts[metric_counts >= 2].index.tolist()
        if comparable_metrics:
            df_plot = df_m[df_m["metric"].isin(comparable_metrics)]
            fig = px.bar(
                df_plot,
                x="metric",
                y="value",
                color="filename",
                barmode="group",
                hover_data=["paper_title", "page", "unit"],
                title="Comparable Reported Evaluation Metrics Across Papers",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(
                "Numeric metrics were reported individually, but the compared papers do not share the same metric names/scales. "
                "Skipping cross-paper bar comparison to avoid misleading charts."
            )
            st.dataframe(df_m, use_container_width=True, hide_index=True)

    render_evidence_inspector(
        [c.to_dict() for c in comp_res.evidence_chunks],
        [c.to_dict() for c in comp_res.verification.verified_citations],
        db=db,
    )


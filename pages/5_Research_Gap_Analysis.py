"""Page 5: Evidence-Based Research Gap Identification & Export."""

from __future__ import annotations

import streamlit as st

from modules.exporter import export_gaps_pdf, export_gaps_txt
from modules.llm_service import LLMServiceError
from modules.ui_helpers import (
    get_active_llm_provider,
    get_core_services,
    inject_academic_style,
    render_evidence_inspector,
    render_sidebar_settings,
)

st.set_page_config(page_title="Research Gap Analysis", page_icon="🔎", layout="wide")
inject_academic_style()
services = get_core_services(st.session_state.get("embedding_model"))
render_sidebar_settings(services)

db = services["db"]
gap_analyzer = services["gap_analyzer"]

st.markdown(
    """
    <div class="academic-header">
        <h2>Evidence-Based Research Gap Analysis</h2>
        <p>Identify explicit author-reported limitations alongside AI-inferred research gaps grounded strictly in the selected papers.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

processed_docs = db.list_documents(status="processed")
if not processed_docs:
    st.warning("No processed PDFs available. Upload papers first.")
    st.stop()

doc_map = {f"{d['title']} ({d['filename']})": d["doc_id"] for d in processed_docs}
selected_labels = st.multiselect(
    "Select Research Papers to Analyze",
    options=list(doc_map.keys()),
    default=list(doc_map.keys())[: min(4, len(doc_map))],
)
selected_ids = [doc_map[lbl] for lbl in selected_labels]

if st.button("Analyze Research Gaps", type="primary", disabled=not selected_ids):
    with st.spinner("Analyzing limitations, datasets, findings, and open directions..."):
        try:
            gap_res = gap_analyzer.analyze_gaps(
                selected_ids,
                provider_override=get_active_llm_provider(services),
            )
            st.session_state["last_gap_result"] = gap_res
        except LLMServiceError as exc:
            st.error(f"AI Model Error: {exc}")
        except Exception as exc:
            st.error(f"Gap analysis failed: {exc}")

gap_res = st.session_state.get("last_gap_result")
if gap_res:
    st.info(gap_res.disclaimer)
    st.success(
        f"Analysis completed in {gap_res.latency_sec}s using `{gap_res.model_used}` "
        f"({len(gap_res.verification.verified_citations)} verified citations)."
    )

    dl1, dl2, _ = st.columns([1, 1, 4])
    dl1.download_button(
        "Export Gap Report (PDF)",
        data=export_gaps_pdf(gap_res),
        file_name="research_gap_analysis.pdf",
        mime="application/pdf",
    )
    dl2.download_button(
        "Export Gap Report (TXT)",
        data=export_gaps_txt(gap_res),
        file_name="research_gap_analysis.txt",
        mime="text/plain",
    )

    st.subheader("1. Explicit Limitations & Future Work Stated by Authors")
    if not gap_res.explicit_gaps:
        st.write("No explicit author-stated limitations were extracted from the retrieved sections.")
    else:
        for i, item in enumerate(gap_res.explicit_gaps, start=1):
            with st.container(border=True):
                st.markdown(f"**{i}. [{item.category}] {item.gap_description}**")
                st.markdown(f"- **Supporting Evidence:** {item.supporting_evidence}")
                st.markdown(f"- **Citations:** {item.citations}")
                st.markdown(f"- **Why It Matters:** {item.why_it_matters}")
                st.markdown(
                    f"- **Future Research Direction:** {item.future_research_direction}"
                )

    st.subheader("2. AI-Inferred Potential Research Gaps (Selected Papers Only)")
    if not gap_res.inferred_gaps:
        st.write("No cross-paper inferred gaps were generated.")
    else:
        for i, item in enumerate(gap_res.inferred_gaps, start=1):
            with st.container(border=True):
                st.markdown(f"**{i}. [{item.category}] {item.gap_description}**")
                st.markdown(f"- **Supporting Evidence:** {item.supporting_evidence}")
                st.markdown(f"- **Citations:** {item.citations}")
                st.markdown(f"- **Why It Matters:** {item.why_it_matters}")
                st.markdown(
                    f"- **Future Research Direction:** {item.future_research_direction}"
                )

    render_evidence_inspector(
        [c.to_dict() for c in gap_res.evidence_chunks],
        [c.to_dict() for c in gap_res.verification.verified_citations],
        db=db,
    )


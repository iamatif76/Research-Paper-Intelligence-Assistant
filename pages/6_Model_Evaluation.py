"""Page 6: Model Evaluation & Quantitative RAG Benchmarking Module."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from modules.evaluator import EvaluationCase, load_eval_dataset
from modules.ui_helpers import (
    get_active_llm_provider,
    get_core_services,
    inject_academic_style,
    render_sidebar_settings,
)

st.set_page_config(page_title="Model Evaluation", page_icon="📊", layout="wide")
inject_academic_style()
services = get_core_services(st.session_state.get("embedding_model"))
active_provider = render_sidebar_settings(services)

settings = services["settings"]
db = services["db"]
evaluator = services["evaluator"]

st.markdown(
    """
    <div class="academic-header">
        <h2>RAG System Evaluation & Benchmarking</h2>
        <p>Measure live retrieval quality (Precision@K, Recall@K, MRR), citation correctness, faithfulness, relevance, and latency.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("Evaluation Methodology", expanded=False):
    st.markdown(
        """
        - **Precision@K**: Fraction of top-K retrieved chunks belonging to expected source paper(s) and containing expected domain terms.
        - **Recall@K**: Fraction of expected source papers retrieved in the top-K results.
        - **Mean Reciprocal Rank (MRR)**: Average of `1 / rank` of the first relevant chunk.
        - **Citation Correctness Rate**: Verified citations (real paper + valid page + present in retrieved chunks) divided by total generated citations.
        - **Citation Completeness**: Share of evaluated responses containing at least one verified citation.
        - **Answer Relevance**: Weighted embedding cosine similarity between the answer and question/reference + expected concept coverage.
        - **Faithfulness to Evidence**: Mean maximum cosine similarity of generated sentences against the retrieved document chunks.
        - **Average Response Time**: Measured wall-clock seconds for retrieval and LLM generation.

        *All numbers displayed here are measured live on your uploaded papers — no scores are hardcoded.*
        """
    )

processed_docs = db.list_documents(status="processed")
if not processed_docs:
    st.warning("Upload at least one processed PDF paper before running evaluation.")
    st.stop()

st.subheader("Configure Benchmark Test Cases")
source_mode = st.radio(
    "Evaluation Dataset Source",
    options=[
        "Auto-generate from Uploaded Papers",
        "Load Sample Benchmark JSON (data/eval_dataset.json)",
        "Custom JSON Test Cases",
    ],
    horizontal=True,
)

cases: list[EvaluationCase] = []
if source_mode == "Auto-generate from Uploaded Papers":
    num_auto = st.slider("Number of auto-generated benchmark questions", 2, 12, 4)
    cases = evaluator.build_auto_cases_from_library(max_cases=num_auto)
elif source_mode == "Load Sample Benchmark JSON (data/eval_dataset.json)":
    loaded = load_eval_dataset(settings.eval_dataset_path)
    st.caption(f"Loaded {len(loaded)} test cases from `{settings.eval_dataset_path.name}`.")
    cases = loaded
else:
    default_custom = json.dumps(
        [
            {
                "question_id": "CUSTOM-1",
                "question": f"What methodology does {processed_docs[0]['title']} propose?",
                "expected_filenames": [processed_docs[0]["filename"]],
                "expected_keywords": ["method", "propose", "model"],
            }
        ],
        indent=2,
    )
    raw_json = st.text_area("Edit Evaluation Cases (JSON Array)", value=default_custom, height=200)
    try:
        parsed = json.loads(raw_json)
        for idx, item in enumerate(parsed, start=1):
            cases.append(
                EvaluationCase(
                    question_id=str(item.get("question_id", f"C-{idx}")),
                    question=str(item["question"]),
                    expected_filenames=item.get("expected_filenames", []),
                    expected_keywords=item.get("expected_keywords", []),
                    reference_answer=item.get("reference_answer", ""),
                )
            )
    except Exception as exc:
        st.error(f"Invalid JSON test cases: {exc}")

if cases:
    with st.expander(f"Preview Test Cases ({len(cases)})", expanded=False):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "ID": c.question_id,
                        "Question": c.question,
                        "Expected Files": ", ".join(c.expected_filenames),
                        "Expected Keywords": ", ".join(c.expected_keywords),
                    }
                    for c in cases
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

c1, c2, c3 = st.columns([2, 1, 1])
run_name = c1.text_input("Evaluation Run Name", value="Benchmark Run")
eval_top_k = c2.slider("Evaluation Top-K", 1, 10, 5)
include_gen = c3.checkbox(
    "Include LLM Generation & Citation Metrics",
    value=True,
    help="Uncheck to benchmark retrieval (Precision@K, Recall@K, MRR) without calling an LLM.",
)

if st.button("Run Live Evaluation", type="primary", disabled=not cases):
    with st.spinner("Running benchmark queries and computing evaluation metrics..."):
        try:
            eval_out = evaluator.evaluate(
                cases,
                top_k=eval_top_k,
                include_generation=include_gen,
                provider_override=active_provider if include_gen else None,
                run_name=run_name,
                save_run=True,
            )
            st.session_state["last_eval_output"] = eval_out
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")

eval_out = st.session_state.get("last_eval_output")
if eval_out:
    m = eval_out["metrics"]
    st.subheader("Measured Evaluation Results")

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Mean Precision@K", f"{m['mean_precision_at_k']:.3f}")
    r2.metric("Mean Recall@K", f"{m['mean_recall_at_k']:.3f}")
    r3.metric("Mean Reciprocal Rank (MRR)", f"{m['mean_mrr']:.3f}")
    r4.metric("Avg Retrieval Latency", f"{m['avg_retrieval_time_sec']:.3f}s")

    if m["include_generation"]:
        g1, g2, g3, g4, g5 = st.columns(5)
        g1.metric(
            "Citation Correctness",
            f"{m['citation_correctness_rate']:.1%}"
            if m["citation_correctness_rate"] is not None
            else "N/A",
        )
        g2.metric(
            "Citation Completeness",
            f"{m['citation_completeness_rate']:.1%}"
            if m["citation_completeness_rate"] is not None
            else "N/A",
        )
        g3.metric(
            "Answer Relevance",
            f"{m['avg_answer_relevance']:.3f}"
            if m["avg_answer_relevance"] is not None
            else "N/A",
        )
        g4.metric(
            "Faithfulness Score",
            f"{m['avg_faithfulness']:.3f}"
            if m["avg_faithfulness"] is not None
            else "N/A",
        )
        g5.metric(
            "Avg Total Response Time",
            f"{m['avg_response_time_sec']:.2f}s"
            if m["avg_response_time_sec"] is not None
            else "N/A",
        )
        if m.get("generation_errors"):
            st.warning(
                "Some generation evaluations encountered LLM errors:\n- "
                + "\n- ".join(m["generation_errors"])
            )

    df_details = pd.DataFrame(eval_out["details"])
    if not df_details.empty:
        metric_cols = [
            c
            for c in [
                "precision_at_k",
                "recall_at_k",
                "mrr",
                "citation_accuracy",
                "answer_relevance",
                "faithfulness",
            ]
            if c in df_details.columns
        ]
        if metric_cols:
            melted = df_details.melt(
                id_vars=["question_id"],
                value_vars=metric_cols,
                var_name="Metric",
                value_name="Score",
            ).dropna()
            if not melted.empty:
                fig = px.bar(
                    melted,
                    x="question_id",
                    y="Score",
                    color="Metric",
                    barmode="group",
                    title="Per-Question Measured Evaluation Metrics",
                )
                fig.update_yaxes(range=[0, 1.05])
                st.plotly_chart(fig, use_container_width=True)

        st.subheader("Per-Question Breakdown")
        st.dataframe(df_details, use_container_width=True, hide_index=True)

st.divider()
st.subheader("Saved Evaluation History")
past_runs = db.list_evaluation_runs()
if not past_runs:
    st.info("No evaluation runs recorded yet.")
else:
    history_rows = [
        {
            "ID": r["id"],
            "Run Name": r["run_name"],
            "Timestamp": r["created_at"],
            "Questions": r["metrics"].get("num_questions"),
            "Precision@K": r["metrics"].get("mean_precision_at_k"),
            "Recall@K": r["metrics"].get("mean_recall_at_k"),
            "MRR": r["metrics"].get("mean_mrr"),
            "Citation Correctness": r["metrics"].get("citation_correctness_rate"),
            "Faithfulness": r["metrics"].get("avg_faithfulness"),
            "Avg Time (s)": r["metrics"].get("avg_response_time_sec"),
        }
        for r in past_runs
    ]
    st.dataframe(pd.DataFrame(history_rows), use_container_width=True, hide_index=True)


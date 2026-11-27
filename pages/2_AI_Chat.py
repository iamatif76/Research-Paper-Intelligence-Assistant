"""Page 2: AI Question Answering Chat with Multi-Paper Selection, Verified Citations & History."""

from __future__ import annotations

import streamlit as st

from modules.exporter import export_chat_history_csv, export_chat_history_txt
from modules.llm_service import LLMServiceError
from modules.ui_helpers import (
    get_active_llm_provider,
    get_core_services,
    inject_academic_style,
    render_evidence_inspector,
    render_sidebar_settings,
)

st.set_page_config(page_title="AI Research Chat", page_icon="💬", layout="wide")
inject_academic_style()
services = get_core_services(st.session_state.get("embedding_model"))
active_provider = render_sidebar_settings(services)

db = services["db"]
rag_pipeline = services["rag_pipeline"]

st.markdown(
    """
    <div class="academic-header">
        <h2>AI Question Answering Across Research Papers</h2>
        <p>Ask questions grounded strictly in uploaded PDFs. Every factual claim is checked against real pages and retrieved chunks.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

processed_docs = db.list_documents(status="processed")
if not processed_docs:
    st.warning("No processed PDFs found. Upload papers in the Dashboard or Research Library first.")
    st.stop()

# Session management sidebar/top bar
sessions = db.list_chat_sessions()
if "active_chat_session_id" not in st.session_state:
    if sessions:
        st.session_state["active_chat_session_id"] = sessions[0]["session_id"]
    else:
        st.session_state["active_chat_session_id"] = db.create_chat_session(
            "Research Session 1", [d["doc_id"] for d in processed_docs]
        )
        sessions = db.list_chat_sessions()

ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([2.5, 1, 1, 1])
session_labels = {
    f"{s['title']} ({s['session_id']})": s["session_id"] for s in sessions
}
current_sid = st.session_state["active_chat_session_id"]
current_label = next(
    (k for k, v in session_labels.items() if v == current_sid),
    list(session_labels.keys())[0],
)
chosen_label = ctrl1.selectbox(
    "Research History Session", options=list(session_labels.keys()), index=list(session_labels.keys()).index(current_label)
)
st.session_state["active_chat_session_id"] = session_labels[chosen_label]
active_session = db.get_chat_session(st.session_state["active_chat_session_id"])

if ctrl2.button("New Session", use_container_width=True):
    new_id = db.create_chat_session(
        f"Research Session {len(sessions) + 1}",
        [d["doc_id"] for d in processed_docs],
    )
    st.session_state["active_chat_session_id"] = new_id
    st.rerun()

if ctrl3.button("Clear Chat", use_container_width=True):
    db.clear_chat_messages(st.session_state["active_chat_session_id"])
    st.rerun()

if ctrl4.button("Delete Session", use_container_width=True) and len(sessions) > 1:
    db.delete_chat_session(st.session_state["active_chat_session_id"])
    remaining = db.list_chat_sessions()
    st.session_state["active_chat_session_id"] = remaining[0]["session_id"]
    st.rerun()

# Selected paper context
doc_label_map = {f"{d['title']} ({d['filename']})": d["doc_id"] for d in processed_docs}
id_to_label = {v: k for k, v in doc_label_map.items()}
saved_ids = [
    did for did in (active_session or {}).get("selected_doc_ids", []) if did in id_to_label
]
default_labels = [id_to_label[did] for did in saved_ids] if saved_ids else list(doc_label_map.keys())

selected_labels = st.multiselect(
    "Selected Papers Context",
    options=list(doc_label_map.keys()),
    default=default_labels,
)
selected_doc_ids = [doc_label_map[lbl] for lbl in selected_labels]
if active_session and set(selected_doc_ids) != set(active_session.get("selected_doc_ids", [])):
    db.update_chat_session(
        active_session["session_id"], selected_doc_ids=selected_doc_ids
    )

# Suggested academic questions
st.caption("Quick Sample Questions:")
sample_qs = [
    "What is the main contribution of this paper?",
    "Which algorithm and dataset were used?",
    "What are the experimental results?",
    "What limitations did the authors mention?",
    "How do the selected papers differ in methodology?",
]
q_cols = st.columns(len(sample_qs))
clicked_sample = None
for i, sq in enumerate(sample_qs):
    if q_cols[i].button(sq, key=f"sample_q_{i}", use_container_width=True):
        clicked_sample = sq

messages = db.get_chat_messages(st.session_state["active_chat_session_id"])

# Export history buttons
if messages:
    exp1, exp2, _ = st.columns([1, 1, 4])
    exp1.download_button(
        "Export Chat (TXT)",
        data=export_chat_history_txt(active_session or {}, messages),
        file_name=f"qa_history_{st.session_state['active_chat_session_id']}.txt",
        mime="text/plain",
    )
    exp2.download_button(
        "Export Chat (CSV)",
        data=export_chat_history_csv(messages),
        file_name=f"qa_history_{st.session_state['active_chat_session_id']}.csv",
        mime="text/csv",
    )

st.divider()

# Render conversation history
for msg in messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            verif = msg.get("verification") or {}
            meta_parts = []
            if msg.get("response_time_sec") is not None:
                meta_parts.append(f"Response time: {msg['response_time_sec']}s")
            if verif.get("verified_count") is not None:
                meta_parts.append(f"Verified citations: {verif['verified_count']}")
            if verif.get("invalid_count"):
                meta_parts.append(f"Invalid removed: {verif['invalid_count']}")
            if meta_parts:
                st.caption(" | ".join(meta_parts))
            render_evidence_inspector(
                msg.get("retrieved_chunks", []),
                msg.get("citations", []),
                db=db,
            )

prompt = st.chat_input("Ask a question about the selected research papers...") or clicked_sample

if prompt:
    sid = st.session_state["active_chat_session_id"]
    if not messages:
        # Name the session cleanly from the first question
        db.update_chat_session(sid, title=prompt[:45] + ("..." if len(prompt) > 45 else ""))

    with st.chat_message("user"):
        st.markdown(prompt)
    db.add_chat_message(session_id=sid, role="user", content=prompt)

    history_for_llm = [
        {"role": m["role"], "content": m["content"]} for m in messages[-6:]
    ]

    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant paper sections and verifying citations..."):
            try:
                result = rag_pipeline.answer_question(
                    prompt,
                    doc_ids=selected_doc_ids,
                    chat_history=history_for_llm,
                    top_k=int(st.session_state.get("top_k", 6)),
                    provider_override=get_active_llm_provider(services),
                )
                st.markdown(result.answer)
                verif_summary = result.verification.to_summary_dict()
                st.caption(
                    f"Model: `{result.model_used or 'Retrieval-only'}` | "
                    f"Time: {result.response_time_sec}s | "
                    f"Verified citations: {verif_summary['verified_count']} | "
                    f"Invalid removed: {verif_summary['invalid_count']}"
                )
                chunks_dicts = [c.to_dict() for c in result.retrieved_chunks]
                cites_dicts = [c.to_dict() for c in result.verification.verified_citations]
                render_evidence_inspector(chunks_dicts, cites_dicts, db=db)

                db.add_chat_message(
                    session_id=sid,
                    role="assistant",
                    content=result.answer,
                    citations=cites_dicts,
                    retrieved_chunks=chunks_dicts,
                    verification=verif_summary,
                    response_time_sec=result.response_time_sec,
                )
            except LLMServiceError as exc:
                st.error(f"AI Model Error: {exc}")
            except Exception as exc:
                st.error(f"Unexpected error while answering: {exc}")


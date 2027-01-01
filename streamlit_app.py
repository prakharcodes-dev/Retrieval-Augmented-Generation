"""
Streamlit Web UI for RAG Document Assistant.
Features state tracking, rerun safety, resource monitoring, batched ingestion,
document validation, RAG evaluation, retrieval comparison, and performance tracking.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import sys
import tempfile
import time
from pathlib import Path
import pandas as pd
import streamlit as st

from app.config.settings import settings
from app.core.exceptions import RAGException, ResourceUnsafeError
from app.core.performance_tracker import performance_tracker
from app.core.resource_guard import ResourceGuard
from app.core.state import OperationState, StateTracker
from app.embeddings.embedding_service import EmbeddingService
from app.evaluation.dataset import EvaluationDataset
from app.evaluation.evaluator import RAGEvaluator
from app.evaluation.comparator import RetrievalComparator
from app.generation.answer_generator import RAGGenerator
from app.ingestion.ingest import ingest_documents
from app.ingestion.validator import DocumentValidator
from app.retrieval.bm25_index import BM25Index
from app.retrieval.vector_retriever import VectorRetriever
from app.vectorstore.chroma_store import ChromaVectorStore

st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📚",
    layout="wide"
)


@st.cache_resource
def get_vector_store():
    embedding_service = EmbeddingService()
    return ChromaVectorStore(
        persist_directory=settings.CHROMA_PERSIST_DIR,
        collection_name=settings.COLLECTION_NAME,
        embedding_service=embedding_service
    )


@st.cache_resource
def get_sparse_index():
    return BM25Index(Path(settings.CHROMA_PERSIST_DIR) / "bm25.sqlite3")


@st.cache_resource
def get_generator():
    return RAGGenerator()


@st.cache_resource
def get_retriever():
    return VectorRetriever(vector_store=get_vector_store(), sparse_index=get_sparse_index())


def ingest_upload(uploaded_file, vector_store) -> dict:
    """Validate and ingest one uploaded document through the existing pipeline."""
    file_bytes = uploaded_file.getvalue()
    validation = DocumentValidator.validate_upload(
        file_bytes=file_bytes,
        filename=uploaded_file.name,
        vector_store=vector_store,
    )
    if not validation.is_valid:
        return {"status": "error", "message": validation.error_message or "Document validation failed."}
    if validation.is_duplicate:
        return {"status": "skipped", "message": f"'{validation.sanitized_filename}' is already indexed."}

    with tempfile.TemporaryDirectory(prefix="rag-upload-") as temp_dir:
        file_path = Path(temp_dir) / validation.sanitized_filename
        file_path.write_bytes(file_bytes)
        result = ingest_documents(file_path, vector_store=vector_store, reset=False)

    if result.get("status") == "success":
        st.session_state.processed_hashes.add(validation.file_hash)
        return {
            "status": "success",
            "message": (
                f"Added {validation.sanitized_filename}: {result.get('chunks_stored', 0)} chunks "
                f"from {result.get('pages_processed', 0)} pages."
            ),
        }
    return {"status": result.get("status", "error"), "message": result.get("error", result.get("message", "Ingestion failed."))}


_NAV_TO_TAB = {
    "Dashboard": "💬 Chat Assistant",
    "Chat Assistant": "💬 Chat Assistant",
    "RAG Evaluation": "🔬 RAG Evaluation",
    "Retrieval Comparison": "⚖️ Retrieval Comparison",
    "Performance Monitor": "⚡ Performance Monitor",
}
_TAB_TO_NAV = {tab: nav for nav, tab in _NAV_TO_TAB.items() if nav != "Dashboard"}


def _sync_tab_from_sidebar() -> None:
    st.session_state.active_content_tab = _NAV_TO_TAB[st.session_state.sidebar_nav]


def _sync_sidebar_from_tab() -> None:
    st.session_state.sidebar_nav = _TAB_TO_NAV.get(
        st.session_state.active_content_tab, "Dashboard"
    )


def _capture_chat_submission() -> None:
    submission = st.session_state.get("chat_composer")
    if not submission:
        return
    if submission.text and submission.text.strip():
        st.session_state.pending_prompt = submission.text.strip()
    if submission.files:
        st.session_state.pending_chat_files = submission.files


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            color-scheme: dark;
            --rag-blue: #69a0ff;
            --rag-blue-soft: #182d4d;
            --rag-ink: #e8eef8;
            --rag-muted: #a7b4c8;
            --rag-border: #29374d;
            --rag-surface: #121d2f;
            --rag-canvas: #0b1220;
        }
        .stApp, [data-testid="stAppViewContainer"] { background: var(--rag-canvas) !important; color: var(--rag-ink) !important; color-scheme: dark; }
        [data-testid="stHeader"] { background: rgba(11,18,32,.94) !important; }
        [data-testid="stToolbar"] { right: 1rem; }
        footer { visibility: hidden; }
        .block-container { max-width: 1480px; padding-top: 1.55rem; padding-bottom: 2rem; }
        section[data-testid="stSidebar"] {
            background: var(--rag-surface);
            border-right: 1px solid var(--rag-border);
        }
        section[data-testid="stSidebar"] > div { padding-top: 1rem; }
        section[data-testid="stSidebar"] [data-testid="stRadio"] { margin:.2rem 0 .9rem; }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] {
            padding:.34rem .55rem; margin:.08rem 0; border-radius:9px; min-height:2.1rem;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
            background:#1a2c47;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p {
            color:#8db6ff !important; font-weight:700;
        }
        .rag-brand {
            display:flex; align-items:center; gap:.75rem; padding:.25rem .25rem 1rem;
            border-bottom:1px solid var(--rag-border); margin-bottom:1rem;
        }
        .rag-brand-mark {
            width:42px; height:42px; display:grid; place-items:center; border-radius:13px;
            color:#fff; background:var(--rag-blue); font-size:1.3rem;
        }
        .rag-brand-title { color:var(--rag-ink); font-size:1.08rem; font-weight:750; line-height:1.2; }
        .rag-brand-subtitle { color:var(--rag-muted); font-size:.72rem; margin-top:.2rem; }
        .rag-kicker { color:var(--rag-muted); font-size:.72rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; margin:.55rem 0 .25rem; }
        section[data-testid="stSidebar"] [data-testid="stMetric"] {
            min-height:5.1rem; padding:.7rem .75rem; border-radius:12px; box-shadow:none;
        }
        section[data-testid="stSidebar"] [data-testid="stMetricLabel"] {
            font-size:.72rem; line-height:1.2; white-space:normal;
        }
        section[data-testid="stSidebar"] [data-testid="stMetricValue"] {
            font-size:1.35rem; line-height:1.1; white-space:nowrap; overflow:visible;
        }
        .rag-hero { display:flex; align-items:center; gap:1rem; margin:.15rem 0 1.15rem; }
        .rag-hero-icon {
            width:68px; height:68px; display:grid; place-items:center; border-radius:20px;
            background:var(--rag-blue-soft); color:var(--rag-blue); font-size:2.2rem; flex:none;
        }
        .rag-hero h1 { color:var(--rag-ink); font-size:clamp(1.7rem, 3vw, 2.45rem); font-weight:760; letter-spacing:-.035em; margin:0; line-height:1.1; }
        .rag-hero p { color:var(--rag-muted); font-size:.94rem; margin:.45rem 0 0; }
        [data-testid="stMetric"] {
            background:var(--rag-surface); border:1px solid var(--rag-border); border-radius:15px;
            padding:1rem 1.05rem; box-shadow:0 4px 14px rgba(30,58,100,.045);
        }
        [data-testid="stMetricLabel"] { color:var(--rag-muted); font-weight:650; }
        [data-testid="stMetricValue"] { color:var(--rag-ink); font-weight:760; }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background:var(--rag-surface); border-color:var(--rag-border); border-radius:16px;
            box-shadow:0 5px 18px rgba(30,58,100,.045);
        }
        .stTabs [data-baseweb="tab-list"] { gap:.45rem; border-bottom:1px solid var(--rag-border); }
        .stTabs [data-baseweb="tab"] { border-radius:10px 10px 0 0; padding:.7rem 1rem; color:#b7c3d5 !important; background:transparent !important; font-weight:650; }
        .stTabs [data-baseweb="tab"] *, .stTabs [data-baseweb="tab"] p { color:inherit !important; }
        .stTabs [data-baseweb="tab"][aria-selected="true"] { background:var(--rag-blue-soft) !important; color:var(--rag-blue) !important; }
        div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
            border-radius:10px; font-weight:650; min-height:2.65rem;
            color:var(--rag-ink) !important; background:#172337 !important;
            border:1px solid var(--rag-border) !important;
        }
        div.stButton > button[kind="primary"], div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
            background:var(--rag-blue) !important; border-color:var(--rag-blue) !important; color:#fff !important;
        }
        div.stButton > button *, div[data-testid="stFormSubmitButton"] > button * { color:inherit !important; }
        [data-testid="stChatInput"] textarea, [data-testid="stChatInput"] [data-baseweb="textarea"] {
            border-radius:14px; color:var(--rag-ink) !important; background:#101a2a !important;
        }
        [data-testid="stChatMessage"] {
            background:#111b2b; border:1px solid #26354a; border-radius:16px;
            padding:.9rem 1rem; margin:.65rem 0; color:var(--rag-ink);
        }
        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p { color:var(--rag-ink); }
        [data-testid="stChatMessage"] [data-testid="stCaptionContainer"] p { color:var(--rag-muted); }
        [data-testid="stChatInput"] { border-color:#34445d !important; }
        section[data-testid="stSidebar"] *, .stMarkdown, .stMarkdown p, .stMarkdown label { color:inherit; }
        [data-testid="stFileUploader"] section { background:#101a2a; border:1px dashed #40516b; border-radius:13px; }
        .rag-welcome { display:flex; align-items:center; gap:.85rem; color:var(--rag-ink); }
        .rag-avatar { display:grid; place-items:center; width:52px; height:52px; flex:none; border-radius:50%; background:#1b3150; font-size:1.7rem; }
        .rag-welcome-copy { background:#15243a; border:1px solid #2a4263; border-radius:15px; padding:.8rem 1rem; }
        .rag-welcome-copy strong { color:var(--rag-ink); }
        .rag-welcome-copy span { display:block; color:var(--rag-muted); font-size:.9rem; margin-top:.16rem; }
        .rag-status { display:flex; align-items:center; gap:.45rem; background:#111b2b; color:#a7b4c8; border:1px solid #1e2a3d; border-radius:7px; padding:.3rem .55rem; margin-top:.35rem; font-size:.76rem; }
        .rag-status-mark { width:8px; height:8px; border-radius:2px; background:#69a0ff; flex:none; }
        .st-key-chat_composer_dock {
            width:100%; box-sizing:border-box; margin-top:.75rem; padding:.55rem .75rem .45rem;
            border:1px solid #29374d;
            border-radius:16px; background:rgba(11,18,32,.97);
            box-shadow:0 8px 24px rgba(0,0,0,.2);
        }
        .st-key-chat_composer_dock [data-testid="stChatInput"] {
            position:static !important; inset:auto !important; width:100% !important; margin:0 !important;
        }
        .st-key-chat_composer_dock [data-testid="stChatInput"] textarea {
            background:#101a2a !important; color:var(--rag-ink) !important;
        }
        .st-key-chat_composer_dock .rag-status {
            background:transparent; border:0; padding:.25rem .35rem 0; margin:0;
        }
        .rag-chat-page-spacer { height:max(0px, calc(100vh - 42rem)); }
        .rag-profile { display:flex; align-items:center; gap:.65rem; padding:.7rem .2rem .1rem; color:var(--rag-ink); font-weight:650; }
        .rag-profile-avatar { display:grid; place-items:center; width:34px; height:34px; border-radius:50%; background:#1b3150; color:var(--rag-blue); }
        @media (max-width: 760px) {
            .block-container { padding-left:1rem; padding-right:1rem; }
            .rag-hero { align-items:flex-start; gap:.7rem; }
            .rag-hero-icon { width:48px; height:48px; border-radius:14px; font-size:1.65rem; }
            .rag-hero p { font-size:.82rem; }
            .stTabs [data-baseweb="tab"] { padding:.55rem .6rem; font-size:.8rem; }
            .st-key-chat_composer_dock { padding:.4rem .55rem; }
            .rag-chat-page-spacer { height:max(0px, calc(100vh - 38rem)); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def require_ui_login() -> None:
    """Require the configured single-account login before exposing shared documents."""
    username = settings.APP_USERNAME.strip()
    password = settings.APP_PASSWORD
    placeholder_password = password.strip().lower() in {
        "replace-with-a-strong-password", "your-password", "placeholder"
    }
    if not username or not password or placeholder_password:
        server_address = str(st.get_option("server.address") or "localhost").strip().lower()
        if server_address not in {"localhost", "127.0.0.1", "::1"}:
            st.error("Set APP_USERNAME and APP_PASSWORD before exposing this app beyond localhost.")
            st.stop()
        return

    if st.session_state.get("authenticated_user") == username:
        return

    st.title("RAG Document Assistant sign in")
    with st.form("rag_login"):
        entered_user = st.text_input("Username")
        entered_password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")
    credentials_match = (
        hmac.compare_digest(entered_user.encode("utf-8"), username.encode("utf-8"))
        and hmac.compare_digest(entered_password.encode("utf-8"), password.encode("utf-8"))
    )
    if submitted and credentials_match:
        st.session_state.authenticated_user = username
        st.rerun()
    if submitted:
        st.error("The username or password is incorrect.")
    st.stop()


def main():
    require_ui_login()
    apply_styles()

    # Session state initialization for rerun idempotency and state tracking
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("processed_hashes", set())
    st.session_state.setdefault("app_state", OperationState.READY)
    st.session_state.setdefault("eval_report", None)
    st.session_state.setdefault("comparison_report", None)
    st.session_state.setdefault("sidebar_nav", "Dashboard")
    st.session_state.setdefault("active_content_tab", "💬 Chat Assistant")
    # Repair adjacent duplicate submissions left in an existing Streamlit session.
    cleaned_messages = []
    for message in st.session_state.messages:
        if (
            message.get("role") == "user"
            and cleaned_messages
            and cleaned_messages[-1].get("role") == "user"
            and cleaned_messages[-1].get("content") == message.get("content")
        ):
            continue
        cleaned_messages.append(message)
    st.session_state.messages = cleaned_messages

    try:
        vector_store = get_vector_store()
        sparse_index = get_sparse_index()
        retriever = get_retriever()
    except Exception as exc:
        st.error(f"Cannot initialize document search: {exc}")
        st.info("Check the configured embedding credentials and vector index. If this is a BM25 synchronization error, restart after resolving the local SQLite/index issue; retrieval will not continue with dense-only results.")
        st.stop()

    with st.sidebar:
        st.markdown(
            "<div class='rag-brand'><div class='rag-brand-mark'>▤</div><div>"
            "<div class='rag-brand-title'>RAG Assistant</div>"
            "<div class='rag-brand-subtitle'>Smart Document Intelligence</div></div></div>",
            unsafe_allow_html=True,
        )
        st.markdown("<div class='rag-kicker'>Workspace</div>", unsafe_allow_html=True)
        st.radio(
            "Navigation",
            list(_NAV_TO_TAB),
            key="sidebar_nav",
            label_visibility="collapsed",
            on_change=_sync_tab_from_sidebar,
        )

        st.markdown("<div class='rag-kicker'>System overview</div>", unsafe_allow_html=True)

        # Memory & Vector Store metrics
        mem_stats = ResourceGuard.get_memory_stats()
        chunk_count = vector_store.get_count()
        doc_count = len(vector_store.get_existing_hashes())

        col1, col2 = st.columns(2, gap="small")
        col1.metric("Documents", doc_count)
        col2.metric("Total Chunks", chunk_count)

        col3, col4 = st.columns(2, gap="small")
        col3.metric("Free RAM (MB)", f"{mem_stats['available_ram_mb']:.0f}")
        app_state = st.session_state.get("app_state", OperationState.READY)
        state_label = getattr(app_state, "value", str(app_state))
        col4.metric("State", state_label)

        st.divider()
        st.subheader("📄 Add documents")
        uploaded_file = st.file_uploader(
            "PDF, TXT or Markdown",
            type=["pdf", "txt", "md", "text"],
            help=f"Maximum file size: {settings.MAX_FILE_SIZE_MB} MB",
        )

        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            # FEATURE 3: Deep Document Validation
            val_res = DocumentValidator.validate_upload(
                file_bytes=file_bytes,
                filename=uploaded_file.name,
                vector_store=vector_store,
            )

            if not val_res.is_valid:
                st.error(f"❌ {val_res.error_message}")
            elif val_res.is_duplicate or val_res.file_hash in st.session_state.processed_hashes:
                st.info(f"ℹ️ Document '{val_res.sanitized_filename}' is already indexed (hash: {val_res.file_hash[:8]}...).")
            else:
                st.success(f"✓ Valid: **{val_res.sanitized_filename}** ({val_res.file_size_mb:.2f} MB, {val_res.total_pages} page(s))")
                for w in val_res.warnings:
                    st.warning(f"⚠️ {w}")

                if st.button("Process Document", type="primary"):
                    st.session_state.app_state = OperationState.INGESTING
                    with st.spinner("Validating and processing document in memory-safe batches..."):
                        tmp_path = None
                        try:
                            # Safe temporary file staging
                            tmp_dir = Path(tempfile.gettempdir()) / "rag_uploads"
                            tmp_dir.mkdir(parents=True, exist_ok=True)
                            tmp_path = tmp_dir / f"{val_res.file_hash[:8]}_{val_res.sanitized_filename}"
                            tmp_path.write_bytes(file_bytes)

                            # Ingest via streaming page batches
                            result = ingest_documents(tmp_path, vector_store=vector_store, reset=False)

                            if result["status"] == "success":
                                st.session_state.processed_hashes.add(val_res.file_hash)
                                st.session_state.app_state = OperationState.READY
                                duration_msg = f" in {result.get('duration_seconds', 0):.2f}s" if "duration_seconds" in result else ""
                                st.success(f"Successfully ingested '{val_res.sanitized_filename}' ({result['chunks_stored']} chunks stored{duration_msg}).")
                                st.rerun()
                            elif result["status"] == "skipped":
                                st.session_state.processed_hashes.add(val_res.file_hash)
                                st.session_state.app_state = OperationState.READY
                                st.info(f"Document '{val_res.sanitized_filename}' already exists in vector store.")
                            else:
                                st.session_state.app_state = OperationState.RECOVERING
                                st.error(f"Ingestion failed: {result.get('error', 'Unknown error')}")
                                ResourceGuard.collect_garbage()
                                st.session_state.app_state = OperationState.READY

                        except Exception as e:
                            st.session_state.app_state = OperationState.RECOVERING
                            st.error(f"Document processing error: {str(e)}")
                            ResourceGuard.collect_garbage()
                            st.session_state.app_state = OperationState.READY
                        finally:
                            if tmp_path is not None and tmp_path.exists():
                                try:
                                    tmp_path.unlink()
                                except Exception:
                                    pass

        with st.expander("⚙️ Settings", expanded=False):
            st.caption("Tune retrieval and diagnostics for this session.")
            top_k = st.slider("Context chunks", min_value=1, max_value=20, value=settings.TOP_K)
            debug_mode = st.toggle("Show retrieved chunks", value=False)
            st.divider()
            st.caption("Clears every document in the shared workspace.")
            if st.button("Clear document index", key="clear_vector_database", type="secondary"):
                try:
                    sparse_index.reset()
                    vector_store.reset()
                    st.session_state.processed_hashes.clear()
                    st.session_state.messages.clear()
                    st.success("The document index was cleared.")
                    st.rerun()
                except Exception as exc:
                    try:
                        sparse_index.sync_from_store(vector_store)
                    except Exception as sync_exc:
                        st.error(
                            "Database clearing failed and index reconciliation also failed "
                            f"({type(sync_exc).__name__}). Search may remain unavailable until repaired."
                        )
                    else:
                        st.error(f"Could not clear the database ({type(exc).__name__}); existing data was reconciled where possible.")

        account_name = st.session_state.get("authenticated_user", "Local workspace")
        st.markdown(
            f"<div class='rag-profile'><div class='rag-profile-avatar'>✦</div>"
            f"<span>{account_name}</span></div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        "<div class='rag-hero'><div class='rag-hero-icon'>▤</div><div>"
        "<h1>RAG Document Assistant</h1>"
        "<p>Production-Ready Retrieval-Augmented Generation System with Benchmark Evaluation &amp; Performance Tracking</p>"
        "</div></div>",
        unsafe_allow_html=True,
    )

    # The sidebar and tabs share state so both navigation surfaces stay in sync.
    tab_chat, tab_eval, tab_compare, tab_perf = st.tabs([
        "💬 Chat Assistant", "🔬 RAG Evaluation", "⚖️ Retrieval Comparison", "⚡ Performance Monitor"
    ], key="active_content_tab", on_change=_sync_sidebar_from_tab)

    # -------------------------------------------------------------
    # TAB 1: Chat Assistant (Preserves existing chatbot interface)
    # -------------------------------------------------------------
    with tab_chat:
        chat_heading, chat_actions = st.columns([7, 1], vertical_alignment="center")
        chat_heading.markdown("### Chat Assistant")
        if st.session_state.messages and chat_actions.button("Clear chat", key="clear_chat_history"):
            st.session_state.messages.clear()
            st.session_state.pop("retry_prompt", None)
            st.rerun()
        prompt = st.session_state.pop("pending_prompt", "")
        pending_chat_files = st.session_state.pop("pending_chat_files", [])
        for attached_file in pending_chat_files:
            with st.spinner(f"Processing {attached_file.name}..."):
                upload_result = ingest_upload(attached_file, vector_store)
            if upload_result["status"] in {"success", "skipped"}:
                st.success(upload_result["message"])
            else:
                st.error(upload_result["message"])

        show_first_question_state = not st.session_state.messages and not prompt
        if show_first_question_state:
            with st.container(border=True):
                st.markdown(
                    "<div class='rag-welcome'><div class='rag-avatar'>🤖</div>"
                    "<div class='rag-welcome-copy'><strong>Hello! 👋</strong>"
                    "<span>Ask me anything about your documents. Answers include source references.</span></div></div>",
                    unsafe_allow_html=True,
                )

        # Render Chat History
        for message in st.session_state.messages:
            avatar = "👤" if message["role"] == "user" else "🤖"
            with st.chat_message(message["role"], avatar=avatar):
                st.markdown(message["content"])
                if "timing" in message and message["timing"]:
                    t_info = message["timing"]
                    st.caption(
                        f"⏱️ Retrieval: {t_info.get('retrieval_ms', 0):.1f}ms ({t_info.get('method', 'Hybrid')}) | "
                        f"Generation: {t_info.get('generation_ms', 0) / 1000.0:.2f}s | "
                        f"Total: {t_info.get('total_ms', 0) / 1000.0:.2f}s"
                    )
                if "sources" in message and message["sources"]:
                    with st.expander("📚 View Sources & Citations"):
                        for src in message["sources"]:
                            st.write(f"- **{src.get('source', 'Unknown')}** (Page {src.get('page_number', 'N/A')})")
                if debug_mode and "chunks" in message and message["chunks"]:
                    with st.expander("🛠️ Debug: Retrieved Chunks"):
                        st.json(message["chunks"])

        retry_prompt = getattr(st.session_state, "retry_prompt", None)
        if retry_prompt and st.button("↻ Retry the last question", key="retry_last_question"):
            st.session_state.pending_prompt = retry_prompt
            st.session_state.retry_prompt = None
            st.rerun()

        if prompt:
            # Bound per-session rendering and memory as chats get longer.
            st.session_state.messages = st.session_state.messages[-18:]
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user", avatar="👤"):
                st.markdown(prompt)

            with st.chat_message("assistant", avatar="🤖"):
                if vector_store.get_count() == 0:
                    resp_text = "No documents found in vector store. Please upload a document using the sidebar to begin."
                    st.warning(resp_text)
                    st.session_state.messages.append({"role": "assistant", "content": resp_text})
                else:
                    st.session_state.app_state = OperationState.RETRIEVING
                    with st.spinner("Searching documents & generating answer..."):
                        try:
                            # FEATURE 4: Timing retrieval
                            t0_retrieval = time.perf_counter()
                            retrieved = retriever.retrieve(prompt, top_k=top_k)
                            t_retrieval_ms = (time.perf_counter() - t0_retrieval) * 1000.0

                            st.session_state.app_state = OperationState.GENERATING
                            generator = get_generator()

                            # FEATURE 4: Timing generation
                            t0_gen = time.perf_counter()
                            result = generator.generate(prompt, retrieved)
                            t_gen_ms = (time.perf_counter() - t0_gen) * 1000.0
                            t_total_ms = t_retrieval_ms + t_gen_ms

                            st.markdown(result.answer)
                            if result.model_used and result.model_used != generator.model_name:
                                st.caption(f"Fallback model used: {result.model_used}")

                            st.caption(
                                f"⏱️ Retrieval: {t_retrieval_ms:.1f}ms (Hybrid RRF) | "
                                f"Generation: {t_gen_ms / 1000.0:.2f}s | "
                                f"Total: {t_total_ms / 1000.0:.2f}s"
                            )

                            if result.citations:
                                with st.expander("📚 View Sources & Citations"):
                                    for c in result.citations:
                                        st.write(f"- **{c.get('source', 'Unknown')}** (Page {c.get('page_number', 'N/A')})")

                            if debug_mode and result.retrieved_chunks:
                                with st.expander("🛠️ Debug: Retrieved Chunks"):
                                    st.json(result.retrieved_chunks)

                            # Record in performance tracker
                            performance_tracker.record_query(
                                query=prompt,
                                retrieval_method="Hybrid RRF",
                                retrieval_ms=t_retrieval_ms,
                                generation_ms=t_gen_ms,
                                chunks_retrieved=len(retrieved),
                                model_used=result.model_used or generator.model_name,
                            )

                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": result.answer,
                                "sources": result.citations,
                                "chunks": result.retrieved_chunks,
                                "timing": {
                                    "retrieval_ms": t_retrieval_ms,
                                    "generation_ms": t_gen_ms,
                                    "total_ms": t_total_ms,
                                    "method": "Hybrid RRF",
                                }
                            })
                            st.session_state.retry_prompt = None
                            st.session_state.app_state = OperationState.READY

                        except Exception as e:
                            st.session_state.app_state = OperationState.RECOVERING
                            from app.core.exceptions import TransientGenerationError
                            err_msg = f"An error occurred while generating response: {str(e)}"
                            if isinstance(e, TransientGenerationError):
                                st.session_state.retry_prompt = prompt
                            st.error(err_msg)
                            st.session_state.messages.append({"role": "assistant", "content": err_msg})
                            ResourceGuard.collect_garbage()
                            st.session_state.app_state = OperationState.READY

        if show_first_question_state:
            st.markdown("<div class='rag-chat-page-spacer'></div>", unsafe_allow_html=True)

        with st.container(key="chat_composer_dock"):
            if show_first_question_state and doc_count > 0:
                st.markdown("##### Suggested questions")
                q_cols = st.columns(3)
                sample_questions = [
                    "What is the summary of the uploaded document?",
                    "What are the key points covered in this file?",
                    "What details or guidelines are mentioned?"
                ]
                for idx, sq in enumerate(sample_questions):
                    if q_cols[idx % 3].button(sq, key=f"sq_{idx}"):
                        st.session_state.pending_prompt = sq
                        st.rerun()

            st.chat_input(
                "Ask a question about your documents...",
                key="chat_composer",
                accept_file="multiple",
                file_type=["pdf", "txt", "md"],
                on_submit=_capture_chat_submission,
            )
            if show_first_question_state:
                st.markdown(
                    "<div class='rag-status'><span class='rag-status-mark'></span>"
                    "Ready to assist. Upload a document or ask a question about your indexed files.</div>",
                    unsafe_allow_html=True,
                )

    # -------------------------------------------------------------
    # TAB 2: RAG Evaluation System (FEATURE 1)
    # -------------------------------------------------------------
    with tab_eval:
        st.subheader("🔬 RAG Evaluation & Testing Suite")
        st.markdown(
            "Evaluate retrieval quality (**Precision@K**, **Recall@K**, **Hit Rate**, **MRR**, **Context Precision**) "
            "and answer text overlap estimates against ground truth test cases."
        )

        dataset_path = Path("data/evaluation/default_eval_dataset.json")
        eval_dataset = None
        if dataset_path.exists():
            try:
                eval_dataset = EvaluationDataset.load_from_file(dataset_path)
            except Exception as e:
                st.error(f"Error loading evaluation dataset: {e}")

        if eval_dataset:
            summary = eval_dataset.summary()
            c_info1, c_info2, c_info3 = st.columns(3)
            c_info1.metric("Benchmark Name", summary["name"])
            c_info2.metric("Total Test Cases", summary["total_samples"])
            c_info3.metric("Version", summary["version"])

            categories = ["All"] + eval_dataset.get_categories()
            c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([2, 1, 1])
            selected_cat = c_ctrl1.selectbox("Filter Category", categories, index=0)
            eval_k = c_ctrl2.slider("Evaluation Top-K", 1, 10, 5, key="eval_k_slider")
            enable_gen = c_ctrl3.checkbox("Evaluate Answers", value=False, help="Runs generation and reports lexical faithfulness and answer token overlap estimates.")

            target_ds = eval_dataset if selected_cat == "All" else eval_dataset.filter_by_category(selected_cat)

            if st.button("🚀 Run RAG Evaluation", type="primary", key="btn_run_eval"):
                with st.spinner(f"Evaluating {len(target_ds)} test cases across retrieval pipeline..."):
                    try:
                        evaluator = RAGEvaluator(top_k=eval_k)
                        generator = get_generator() if enable_gen else None
                        report = evaluator.evaluate_pipeline(
                            dataset=target_ds,
                            retriever=retriever,
                            generator=generator,
                            top_k=eval_k,
                            evaluate_answers=enable_gen,
                        )
                        st.session_state.eval_report = report
                    except Exception as exc:
                        st.session_state.eval_report = None
                        st.error(f"Evaluation stopped because a retrieval or generation request failed: {exc}")

            report = st.session_state.eval_report
            if report:
                st.markdown("### 📊 Evaluation Metrics")
                m_cols = st.columns(5)
                m_cols[0].metric(f"Precision@{report.top_k}", f"{report.mean_precision * 100:.1f}%")
                m_cols[1].metric(f"Recall@{report.top_k}", f"{report.mean_recall * 100:.1f}%")
                m_cols[2].metric("Hit Rate", f"{report.hit_rate * 100:.1f}%")
                m_cols[3].metric("MRR", f"{report.mrr:.4f}")
                m_cols[4].metric("Context Precision", f"{report.mean_context_precision:.4f}")

                if report.mean_faithfulness is not None or report.mean_answer_relevancy is not None:
                    g_cols = st.columns(3)
                    if report.mean_faithfulness is not None:
                        g_cols[0].metric("Lexical Faithfulness Estimate", f"{report.mean_faithfulness * 100:.1f}%")
                    if report.mean_answer_relevancy is not None:
                        g_cols[1].metric("Answer Token Match", f"{report.mean_answer_relevancy * 100:.1f}%")
                    g_cols[2].metric("Avg Retrieval Latency", f"{report.mean_retrieval_latency_ms:.1f} ms")
                else:
                    st.caption(f"⏱️ Average Retrieval Latency: **{report.mean_retrieval_latency_ms:.2f} ms**")

                st.markdown("#### 📋 Detailed Query Results")
                df_results = report.to_dataframe()
                st.dataframe(df_results, width="stretch")

                d_col1, d_col2 = st.columns(2)
                d_col1.download_button(
                    label="📥 Download Report (JSON)",
                    data=report.to_json(),
                    file_name=f"rag_evaluation_report_{report.top_k}k.json",
                    mime="application/json",
                )
                d_col2.download_button(
                    label="📥 Download Results (CSV)",
                    data=report.to_csv(),
                    file_name=f"rag_evaluation_results_{report.top_k}k.csv",
                    mime="text/csv",
                )
        else:
            st.warning("No evaluation dataset found in `data/evaluation/default_eval_dataset.json`.")

    # -------------------------------------------------------------
    # TAB 3: Retrieval Method Comparison (FEATURE 2)
    # -------------------------------------------------------------
    with tab_compare:
        st.subheader("⚖️ Retrieval Method Comparison")
        st.markdown(
            "Empirically benchmark and compare **Vector Search (Dense)**, **BM25 Search (Sparse)**, "
            "and **Hybrid Search (Dense + Sparse RRF)** across identical queries under identical conditions."
        )

        cmp_k = st.slider("Comparison Top-K", 1, 10, 5, key="cmp_k_slider")

        if st.button("⚖️ Compare All 3 Retrieval Methods", type="primary", key="btn_run_compare"):
            if not eval_dataset:
                st.error("Evaluation dataset is required for comparison.")
            else:
                with st.spinner("Benchmarking Vector, BM25, and Hybrid RRF across evaluation test suite..."):
                    comparator = RetrievalComparator(top_k=cmp_k)
                    comparison_report = comparator.compare_methods(
                        dataset=eval_dataset,
                        vector_store=vector_store,
                        sparse_index=sparse_index,
                        hybrid_retriever=retriever,
                        top_k=cmp_k,
                    )
                    st.session_state.comparison_report = comparison_report

        cmp_rep = st.session_state.comparison_report
        if cmp_rep:
            st.success(f"🏆 Best Overall Retrieval Method: **{cmp_rep.best_overall_method}**")

            with st.expander("📌 Key Benchmark Findings", expanded=True):
                for f in cmp_rep.key_findings:
                    st.markdown(f"- {f}")

            st.markdown("#### 📊 Metric Comparison Table")
            cmp_df = cmp_rep.to_dataframe()
            st.dataframe(cmp_df, width="stretch")

            # Comparative Charts
            c_chart1, c_chart2 = st.columns(2)
            with c_chart1:
                st.markdown("##### 🎯 Accuracy Metrics Comparison")
                acc_df = cmp_df.set_index("Retrieval Method")[[f"Precision@{cmp_rep.top_k}", f"Recall@{cmp_rep.top_k}", "Hit Rate", "MRR"]]
                st.bar_chart(acc_df)

            with c_chart2:
                st.markdown("##### ⚡ Latency Comparison (ms)")
                lat_df = cmp_df.set_index("Retrieval Method")[["Avg Latency (ms)"]]
                st.bar_chart(lat_df)

            cd_col1, cd_col2 = st.columns(2)
            cd_col1.download_button(
                label="📥 Download Comparison (CSV)",
                data=cmp_rep.to_csv(),
                file_name="retrieval_comparison_report.csv",
                mime="text/csv",
            )
            cd_col2.download_button(
                label="📥 Download Comparison (JSON)",
                data=cmp_rep.to_json(),
                file_name="retrieval_comparison_report.json",
                mime="application/json",
            )

    # -------------------------------------------------------------
    # TAB 4: Performance Monitor (FEATURE 4)
    # -------------------------------------------------------------
    with tab_perf:
        st.subheader("⚡ Retrieval & Generation Performance Monitor")
        st.markdown("Real-time latency metrics, percentiles, method breakdowns, and ingestion throughput tracking.")

        summary = performance_tracker.get_summary()

        p_col1, p_col2, p_col3, p_col4 = st.columns(4)
        p_col1.metric("Total Queries Tracked", summary["total_queries"])
        p_col2.metric("Avg Retrieval Latency", f"{summary['avg_retrieval_ms']:.1f} ms")
        p_col3.metric("Avg Generation Latency", f"{summary['avg_generation_ms']:.1f} ms")
        p_col4.metric("Avg Total QA Time", f"{summary['avg_total_ms']:.1f} ms")

        p_sub1, p_sub2 = st.columns(2)
        p_sub1.metric("P50 Total Latency", f"{summary['p50_total_ms']:.1f} ms")
        p_sub2.metric("P95 Total Latency", f"{summary['p95_total_ms']:.1f} ms")

        if summary["by_method"]:
            st.markdown("#### 🔍 Performance Breakdown by Retrieval Method")
            method_rows = []
            for method_name, m_data in summary["by_method"].items():
                method_rows.append({
                    "Method": method_name,
                    "Query Count": m_data["count"],
                    "Avg Latency (ms)": m_data["avg_retrieval_ms"],
                    "Min Latency (ms)": m_data["min_ms"],
                    "Max Latency (ms)": m_data["max_ms"],
                })
            st.dataframe(pd.DataFrame(method_rows), width="stretch")

        st.markdown("#### 📜 Recent Query Traces")
        recent_queries = performance_tracker.get_recent_query_records(limit=25)
        if recent_queries:
            df_queries = pd.DataFrame(recent_queries)
            st.dataframe(df_queries, width="stretch")
        else:
            st.info("No queries tracked yet in this session. Ask questions in the Chat Assistant tab to populate live performance traces.")

        recent_ingests = performance_tracker.get_recent_ingestion_records(limit=10)
        if recent_ingests:
            st.markdown("#### 📦 Recent Ingestion Traces")
            st.dataframe(pd.DataFrame(recent_ingests), width="stretch")

        if st.button("🗑️ Reset Performance History", key="btn_reset_perf"):
            performance_tracker.reset()
            st.success("Performance logs cleared.")
            st.rerun()


if __name__ == "__main__":
    main()

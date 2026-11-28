"""Streamlit web application for Marginalia, a PDF chatbot using RAG.

Provides a polished, modern, interview-ready chat interface where users can
upload multiple PDF documents, index them into ChromaDB using Gemini
embeddings, and ask grounded questions with cited sources.
"""

from __future__ import annotations

import html
import sys
from typing import Any, Dict, List

# On Linux hosts (such as Streamlit Community Cloud), swap older system sqlite3
# for pysqlite3-binary before ChromaDB is imported.
try:
    import sqlite3

    if tuple(int(part) for part in sqlite3.sqlite_version.split(".")[:3]) < (3, 35, 0):
        import pysqlite3  # type: ignore[import-not-found]

        sys.modules["sqlite3"] = pysqlite3
except Exception:
    pass

import streamlit as st

try:
    from config import ConfigurationError, Settings, get_settings
    from rag_pipeline import (
        EmbeddingGenerationError,
        LLMGenerationError,
        PDFExtractionError,
        PDFValidationError,
        RAGPipelineError,
        SourceReference,
        VectorStoreError,
        answer_question,
        clear_knowledge_base,
        get_knowledge_base_summary,
        index_uploaded_pdfs,
    )
except ModuleNotFoundError as exc:
    st.set_page_config(page_title="Marginalia | Setup Error", page_icon="⚠️")
    st.error(
        f"Missing required Python dependency: `{exc.name}`.\n\n"
        "Please activate your virtual environment and run:\n\n"
        "```powershell\npip install -r requirements.txt\n```"
    )
    st.stop()

# ---------------------------------------------------------------------------
# Page Configuration (must be the first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Marginalia • Ask Questions About Your PDFs",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Styling (Modern Dark & Light Adaptive Glassmorphic Theme)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }

        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2.5rem;
            max-width: 1060px;
        }

        /* Sidebar polish */
        section[data-testid="stSidebar"] {
            border-right: 1px solid rgba(148, 163, 184, 0.16);
        }

        .sidebar-brand {
            padding: 1rem 1.05rem;
            border-radius: 16px;
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.18), rgba(14, 165, 233, 0.14));
            border: 1px solid rgba(129, 140, 248, 0.28);
            margin-bottom: 1rem;
        }
        .sidebar-brand-title {
            font-size: 1.15rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0 0 0.2rem 0;
        }
        .sidebar-brand-sub {
            font-size: 0.8rem;
            opacity: 0.78;
            margin: 0;
        }

        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.35rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 0.85rem;
        }
        .status-ok {
            background: rgba(16, 185, 129, 0.14);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }
        .status-err {
            background: rgba(239, 68, 68, 0.14);
            color: #f87171;
            border: 1px solid rgba(239, 68, 68, 0.35);
        }

        .stat-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.65rem;
            margin: 0.5rem 0 0.85rem 0;
        }
        .stat-card {
            padding: 0.75rem 0.85rem;
            border-radius: 12px;
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.18);
        }
        .stat-label {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            opacity: 0.7;
            margin-bottom: 0.2rem;
        }
        .stat-value {
            font-size: 1.35rem;
            font-weight: 700;
            line-height: 1.1;
        }

        .doc-item {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.45rem 0.65rem;
            margin-bottom: 0.35rem;
            border-radius: 10px;
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.15);
            font-size: 0.82rem;
            word-break: break-word;
        }

        /* Hero Banner */
        .hero-card {
            position: relative;
            padding: 1.55rem 1.75rem;
            border-radius: 20px;
            background:
                radial-gradient(circle at top right, rgba(56, 189, 248, 0.18), transparent 45%),
                radial-gradient(circle at bottom left, rgba(99, 102, 241, 0.18), transparent 50%),
                rgba(148, 163, 184, 0.06);
            border: 1px solid rgba(148, 163, 184, 0.22);
            margin-bottom: 1.15rem;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.12);
        }
        .hero-badge {
            display: inline-block;
            padding: 0.22rem 0.7rem;
            border-radius: 999px;
            font-size: 0.73rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            background: rgba(99, 102, 241, 0.18);
            color: #a5b4fc;
            border: 1px solid rgba(129, 140, 248, 0.35);
            margin-bottom: 0.65rem;
        }
        .hero-title {
            font-size: 1.95rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            margin: 0 0 0.4rem 0;
            line-height: 1.2;
        }
        .hero-subtitle {
            font-size: 0.96rem;
            opacity: 0.84;
            margin: 0 0 1rem 0;
            line-height: 1.5;
        }
        .telemetry-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .telemetry-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            font-size: 0.77rem;
            font-weight: 500;
            background: rgba(148, 163, 184, 0.10);
            border: 1px solid rgba(148, 163, 184, 0.20);
        }

        /* 3-Step Onboarding Cards */
        .step-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.85rem;
            margin: 0.5rem 0 1.25rem 0;
        }
        @media (max-width: 768px) {
            .step-grid {
                grid-template-columns: 1fr;
            }
        }
        .step-card {
            padding: 1rem 1.1rem;
            border-radius: 16px;
            background: rgba(148, 163, 184, 0.06);
            border: 1px solid rgba(148, 163, 184, 0.18);
        }
        .step-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 26px;
            height: 26px;
            border-radius: 8px;
            font-size: 0.8rem;
            font-weight: 700;
            background: linear-gradient(135deg, #6366f1, #0ea5e9);
            color: #ffffff;
            margin-bottom: 0.55rem;
        }
        .step-title {
            font-size: 0.94rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
        }
        .step-desc {
            font-size: 0.82rem;
            opacity: 0.78;
            margin: 0;
            line-height: 1.45;
        }

        /* Chat Messages & Source Citations */
        [data-testid="stChatMessage"] {
            padding: 1rem 1.15rem;
            border-radius: 16px;
            border: 1px solid rgba(148, 163, 184, 0.14);
            background: rgba(148, 163, 184, 0.04);
            margin-bottom: 0.75rem;
        }

        .source-chips-wrap {
            margin-top: 0.65rem;
            margin-bottom: 0.35rem;
        }
        .source-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.24rem 0.68rem;
            margin: 0.18rem 0.35rem 0.18rem 0;
            border-radius: 999px;
            font-size: 0.77rem;
            font-weight: 600;
            background: rgba(56, 189, 248, 0.12);
            color: #7dd3fc;
            border: 1px solid rgba(56, 189, 248, 0.28);
        }

        .excerpt-card {
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.55rem;
            border-radius: 10px;
            background: rgba(148, 163, 184, 0.06);
            border-left: 3px solid #6366f1;
        }
        .excerpt-meta {
            font-size: 0.79rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }
        .excerpt-body {
            font-size: 0.82rem;
            opacity: 0.85;
            line-height: 1.5;
            margin: 0;
        }

        /* Primary Button Polish */
        div.stButton > button[kind="primary"] {
            border-radius: 12px;
            font-weight: 600;
            background: linear-gradient(135deg, #6366f1, #0ea5e9);
            border: none;
            color: #ffffff;
            transition: transform 0.12s ease, opacity 0.12s ease;
        }
        div.stButton > button[kind="primary"]:hover {
            transform: translateY(-1px);
            opacity: 0.95;
        }
        div.stButton > button[kind="secondary"] {
            border-radius: 12px;
            font-weight: 500;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Initialize Streamlit session state variables on first load."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_processed_files" not in st.session_state:
        st.session_state.last_processed_files = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0


def serialize_sources(sources: List[SourceReference]) -> List[Dict[str, Any]]:
    """Convert SourceReference dataclasses into plain dicts for session_state."""
    return [
        {
            "source": src.source,
            "page": src.page,
            "score": src.score,
            "excerpt": src.excerpt,
        }
        for src in sources
    ]


def render_sources(sources: List[Dict[str, Any]]) -> None:
    """Render cited source badges and expandable retrieved excerpts."""
    if not sources:
        return

    unique_labels: List[str] = []
    seen = set()
    for src in sources:
        safe_name = html.escape(str(src["source"]))
        label = f"📄 {safe_name} • Page {src['page']}"
        if label not in seen:
            seen.add(label)
            unique_labels.append(label)

    chips_html = "".join(f"<span class='source-chip'>{label}</span>" for label in unique_labels)
    st.markdown(f"<div class='source-chips-wrap'>{chips_html}</div>", unsafe_allow_html=True)

    with st.expander("View retrieved source excerpts", expanded=False):
        for idx, src in enumerate(sources, start=1):
            safe_name = html.escape(str(src["source"]))
            safe_excerpt = html.escape(str(src["excerpt"]))
            match_pct = int(round(float(src["score"]) * 100))
            st.markdown(
                f"""
                <div class="excerpt-card">
                    <div class="excerpt-meta">
                        {idx}. {safe_name} — Page {src['page']} &nbsp;|&nbsp; {match_pct}% semantic match
                    </div>
                    <p class="excerpt-body">{safe_excerpt}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Sidebar: Document Upload, Indexing, and Knowledge Base Controls
# ---------------------------------------------------------------------------
def render_sidebar(
    settings: Settings | None,
    config_error: str | None,
    saved_pdfs: List[str],
    chunk_count: int,
) -> None:
    """Render the sidebar for PDF uploads, processing, and session controls."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">✨ Marginalia</div>
                <p class="sidebar-brand-sub">RAG Workspace • Gemini + ChromaDB</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if config_error:
            st.markdown(
                "<div class='status-pill status-err'>● API Key Missing</div>",
                unsafe_allow_html=True,
            )
            st.error(config_error)
            st.info(
                "Add your key locally in `.env`:\n\n"
                "`GOOGLE_API_KEY=your_actual_gemini_api_key`\n\n"
                "Or on **Streamlit Community Cloud**, add it in **App Settings → Secrets**."
            )
        else:
            st.markdown(
                "<div class='status-pill status-ok'>● Gemini API Connected</div>",
                unsafe_allow_html=True,
            )

        uploaded_files = st.file_uploader(
            "Upload PDF documents",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"pdf_uploader_{st.session_state.uploader_key}",
            help="Upload one or more text-based PDFs (up to 50 MB each).",
        )

        replace_existing = st.checkbox(
            "Replace previous documents",
            value=False,
            help="Clears existing ChromaDB vectors before indexing the newly uploaded PDFs.",
        )

        process_disabled = bool(config_error) or not uploaded_files
        if st.button(
            "🚀 Process Documents",
            type="primary",
            use_container_width=True,
            disabled=process_disabled,
        ):
            assert settings is not None
            with st.status("Building vector index...", expanded=True) as status:
                try:
                    st.write("1. Validating and extracting text from PDFs...")
                    st.write("2. Splitting pages into overlapping chunks...")
                    progress_placeholder = st.empty()
                    progress_placeholder.write(
                        "3. Generating Gemini embeddings & storing in ChromaDB..."
                    )
                    result = index_uploaded_pdfs(
                        uploaded_files=uploaded_files,
                        settings=settings,
                        replace_existing=replace_existing,
                        progress_callback=lambda msg: progress_placeholder.write(f"3. {msg}"),
                    )
                    st.session_state.last_processed_files = result.processed_files
                    status.update(label="Documents indexed successfully!", state="complete")
                    st.success(
                        f"Indexed **{len(result.processed_files)}** PDF(s) "
                        f"({result.total_pages_with_text} pages, {result.total_chunks} chunks)."
                    )
                    st.rerun()
                except (PDFValidationError, PDFExtractionError) as exc:
                    status.update(label="Document error", state="error")
                    st.error(str(exc))
                except (EmbeddingGenerationError, VectorStoreError) as exc:
                    status.update(label="Indexing error", state="error")
                    st.error(str(exc))
                except RAGPipelineError as exc:
                    status.update(label="Processing error", state="error")
                    st.error(str(exc))
                except Exception as exc:
                    status.update(label="Unexpected error", state="error")
                    st.error(f"Unexpected error while processing PDFs: {exc}")

        st.divider()
        st.markdown("##### 📊 Knowledge Base")

        st.markdown(
            f"""
            <div class="stat-grid">
                <div class="stat-card">
                    <div class="stat-label">PDFs Saved</div>
                    <div class="stat-value">{len(saved_pdfs)}</div>
                </div>
                <div class="stat-card">
                    <div class="stat-label">Vector Chunks</div>
                    <div class="stat-value">{chunk_count}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if saved_pdfs:
            with st.expander(f"Indexed PDFs ({len(saved_pdfs)})", expanded=True):
                for pdf_name in saved_pdfs:
                    safe_pdf = html.escape(pdf_name)
                    st.markdown(
                        f"<div class='doc-item'>📄 <span>{safe_pdf}</span></div>",
                        unsafe_allow_html=True,
                    )
        else:
            st.caption("No PDFs indexed yet. Upload a PDF above to begin.")

        st.divider()
        col_clear, col_reset = st.columns(2)
        with col_clear:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()
        with col_reset:
            if st.button(
                "♻️ Reset DB",
                use_container_width=True,
                disabled=bool(config_error),
                help="Deletes all ChromaDB vectors and saved PDFs in data/.",
            ):
                assert settings is not None
                try:
                    clear_knowledge_base(settings, remove_saved_pdfs=True)
                    st.session_state.last_processed_files = []
                    st.session_state.messages = []
                    st.session_state.uploader_key += 1
                    st.rerun()
                except RAGPipelineError as exc:
                    st.error(str(exc))

        with st.expander("ℹ️ Architecture & Cloud Note", expanded=False):
            st.markdown(
                """
                **How RAG Works Here:**
                1. **Extract:** PyPDF reads text page-by-page.
                2. **Chunk:** Text splits into 1,000-char overlapping chunks.
                3. **Embed:** Gemini converts chunks into vectors stored in ChromaDB.
                4. **Retrieve & Answer:** Only relevant chunks are sent to Gemini.

                **Cloud Storage Note:**
                On Streamlit Community Cloud, local `chroma_db/` resets on container
                restarts. For production persistence, use a managed vector DB such as
                **Chroma Cloud**, **Pinecone**, or **Qdrant Cloud**.
                """
            )


# ---------------------------------------------------------------------------
# Main Onboarding & Suggested Prompts
# ---------------------------------------------------------------------------
def render_empty_state(has_indexed_docs: bool) -> None:
    """Render visual 3-step onboarding cards and 1-click prompt suggestions."""
    st.markdown(
        """
        <div class="step-grid">
            <div class="step-card">
                <div class="step-num">1</div>
                <div class="step-title">Upload PDFs</div>
                <p class="step-desc">Add one or multiple PDF files in the left sidebar.</p>
            </div>
            <div class="step-card">
                <div class="step-num">2</div>
                <div class="step-title">Index with Gemini</div>
                <p class="step-desc">Click <b>Process Documents</b> to embed and store chunks in ChromaDB.</p>
            </div>
            <div class="step-card">
                <div class="step-num">3</div>
                <div class="step-title">Ask &amp; Verify Sources</div>
                <p class="step-desc">Get answers strictly grounded in your PDFs with page citations.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if has_indexed_docs:
        st.markdown("##### 💡 Try a quick question")
        suggestions = [
            "Summarize the key details of the uploaded documents in bullet points.",
            "What important dates, roles, or deadlines are mentioned?",
            "What benefits, terms, or highlights are included?",
            "What is the salary or pricing mentioned? (Grounding check)",
        ]
        cols = st.columns(2)
        for idx, suggestion in enumerate(suggestions):
            with cols[idx % 2]:
                if st.button(f"✨ {suggestion}", key=f"suggest_{idx}", use_container_width=True):
                    st.session_state.pending_question = suggestion
                    st.rerun()


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    """Run the Streamlit interface for Marginalia."""
    init_session_state()

    settings: Settings | None = None
    config_error: str | None = None
    try:
        settings = get_settings(require_api_key=True)
    except ConfigurationError as exc:
        config_error = str(exc)

    saved_pdfs, chunk_count = (
        get_knowledge_base_summary(settings) if settings else ([], 0)
    )

    render_sidebar(settings, config_error, saved_pdfs, chunk_count)

    # Hero Banner with Live Telemetry Pills
    llm_label = html.escape(settings.llm_model) if settings else "gemini-3.5-flash-lite"
    emb_label = html.escape(settings.embedding_model) if settings else "gemini-embedding-001"

    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-badge">Retrieval-Augmented Generation</div>
            <div class="hero-title">📚 Marginalia</div>
            <p class="hero-subtitle">
                Chat with your PDFs using semantic search in <b>ChromaDB</b> and grounded
                answers from <b>Google Gemini</b> — with verifiable page citations.
            </p>
            <div class="telemetry-row">
                <span class="telemetry-pill">⚡ LLM: <b>{llm_label}</b></span>
                <span class="telemetry-pill">🧬 Embeddings: <b>{emb_label}</b></span>
                <span class="telemetry-pill">🗄️ Vector DB: <b>ChromaDB</b></span>
                <span class="telemetry-pill">📄 Ready: <b>{len(saved_pdfs)} PDF(s) • {chunk_count} chunks</b></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.messages:
        render_empty_state(has_indexed_docs=chunk_count > 0)

    # Render existing chat history
    for message in st.session_state.messages:
        avatar = "🧑‍💻" if message["role"] == "user" else "✨"
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                render_sources(message["sources"])

    # Chat input box + quick-prompt support
    typed_question = st.chat_input("Ask anything about your uploaded PDFs...")
    pending_question = st.session_state.pop("pending_question", None)
    user_question = pending_question if pending_question is not None else typed_question

    if user_question is not None:
        cleaned_question = user_question.strip()

        if not cleaned_question:
            st.warning("Please enter a question before submitting.")
            return

        if config_error or settings is None:
            st.error(
                config_error
                or "Application is not configured. Please set GOOGLE_API_KEY first."
            )
            return

        # Display and store the user's question
        st.session_state.messages.append({"role": "user", "content": cleaned_question})
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(cleaned_question)

        # Generate and display the grounded AI response
        with st.chat_message("assistant", avatar="✨"):
            with st.spinner("Searching your PDFs and crafting a grounded answer..."):
                try:
                    rag_response = answer_question(cleaned_question, settings)
                    st.markdown(rag_response.answer)

                    serialized_sources = serialize_sources(rag_response.sources)
                    if serialized_sources:
                        render_sources(serialized_sources)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": rag_response.answer,
                            "sources": serialized_sources,
                        }
                    )
                except (
                    ConfigurationError,
                    EmbeddingGenerationError,
                    VectorStoreError,
                    LLMGenerationError,
                    RAGPipelineError,
                ) as exc:
                    error_text = f"⚠️ {exc}"
                    st.error(error_text)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": error_text, "sources": []}
                    )
                except Exception as exc:
                    error_text = f"⚠️ An unexpected error occurred: {exc}"
                    st.error(error_text)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": error_text, "sources": []}
                    )


if __name__ == "__main__":
    main()

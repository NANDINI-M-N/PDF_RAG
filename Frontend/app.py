import base64

import requests
import streamlit as st
BACKEND_URL = "http://localhost:8000"

st.set_page_config(
    page_title="PDF Q&A",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Minimal styling ────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
        /* tighten top padding */
        .block-container { padding-top: 1.5rem; }

        /* PDF iframe wrapper */
        .pdf-wrapper iframe {
            border: 1px solid #e0e0e0;
            border-radius: 8px;
        }

        /* Chat area scroll */
        section[data-testid="stVerticalBlock"] > div:has(> .stChatMessage) {
            overflow-y: auto;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session state ──────────────────────────────────────────────────────────────
for key, default in [
    ("messages", []),
    ("current_file", None),
    ("pdf_bytes", None),
    ("ingested", False),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ── Header ─────────────────────────────────────────────────────────────────────
st.title("📄 PDF Q&A")
st.caption("Upload a PDF, preview it on the left, and ask questions on the right.")
st.divider()


# ── File uploader ──────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"],
    label_visibility="collapsed",
)


def _ingest(filename: str, pdf_bytes: bytes) -> bool:
    """Send PDF to the backend /ingest_pdf endpoint. Returns True on success."""
    try:
        resp = requests.post(
            f"{BACKEND_URL}/ingest_pdf",
            files={"file": (filename, pdf_bytes, "application/pdf")},
            timeout=120,
        )
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach the backend. Make sure it is running at `localhost:8000`.")
        return False

    if resp.status_code == 200:
        data = resp.json()
        st.toast(
            f"✅ **{filename}** ingested — {data['pages']} page(s), {data['chunks']} chunks.",
            icon="✅",
        )
        return True

    st.error(f"Backend error {resp.status_code}: {resp.text}")
    return False


def _query(question: str) -> str:
    """Send question to /query_pdf. Returns answer string."""
    try:
        resp = requests.post(
            f"{BACKEND_URL}/query_pdf",
            json={"question": question},
            timeout=60,
        )
    except requests.exceptions.ConnectionError:
        return "⚠️ Cannot reach the backend."

    if resp.status_code == 200:
        return resp.json().get("answer", "No answer returned.")
    return f"⚠️ Backend error {resp.status_code}."


# ── Handle upload ──────────────────────────────────────────────────────────────
if uploaded:
    raw = uploaded.read()

    if raw:  # non-empty read → new file
        if uploaded.name != st.session_state.current_file:
            # Brand-new file: reset everything
            st.session_state.current_file = uploaded.name
            st.session_state.pdf_bytes = raw
            st.session_state.ingested = False
            st.session_state.messages = []
        else:
            # Same file, keep bytes fresh
            st.session_state.pdf_bytes = raw

    # Ingest once per file
    if not st.session_state.ingested and st.session_state.pdf_bytes:
        with st.spinner(f"Ingesting **{st.session_state.current_file}** …"):
            ok = _ingest(st.session_state.current_file, st.session_state.pdf_bytes)
        if ok:
            st.session_state.ingested = True
        else:
            st.stop()


# ── Two-column layout ──────────────────────────────────────────────────────────
if st.session_state.pdf_bytes:
    left_col, right_col = st.columns([1, 1], gap="large")

    # ── LEFT: PDF preview ──────────────────────────────────────────────────────
    with left_col:
        st.subheader("Preview", divider="gray")
        b64 = base64.b64encode(st.session_state.pdf_bytes).decode()
        st.markdown(
            f'<div class="pdf-wrapper">'
            f'<iframe src="data:application/pdf;base64,{b64}" '
            f'width="100%" height="780px"></iframe>'
            f"</div>",
            unsafe_allow_html=True,
        )

    # ── RIGHT: Chat ────────────────────────────────────────────────────────────
    with right_col:
        st.subheader("Ask about the PDF", divider="gray")

        # Scrollable chat history
        chat_area = st.container(height=660, border=False)
        with chat_area:
            if not st.session_state.messages:
                st.markdown(
                    "<p style='color: gray; margin-top: 1rem;'>"
                    "Ask your first question below…"
                    "</p>",
                    unsafe_allow_html=True,
                )
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

        # Chat input (pinned at bottom)
        question = st.chat_input(
            "Ask a question about the PDF…",
            disabled=not st.session_state.ingested,
        )

        if question:
            st.session_state.messages.append({"role": "user", "content": question})

            with st.spinner("Thinking…"):
                answer = _query(question)

            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.rerun()

else:
    st.info("👆 Upload a PDF above to get started.")

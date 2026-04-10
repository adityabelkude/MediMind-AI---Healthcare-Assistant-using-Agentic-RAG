# ─────────────────────────────────────────────
#  app.py  –  Streamlit Frontend
# ─────────────────────────────────────────────
"""
Healthcare Assistant – Agentic RAG
Run with:  streamlit run app.py
"""

import time
import streamlit as st

from agent import HealthcareAgent
from rag_pipeline import RAGPipeline
from utils import is_supported_file, save_uploaded_file, logger

# ─────────────────────────────────────────────
#  Page configuration
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Healthcare Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  Custom CSS  (clean medical aesthetic)
# ─────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Import fonts ── */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&family=Instrument+Serif:ital@0;1&display=swap');

    /* ── Root variables ── */
    :root {
        --bg:       #f4f7f9;
        --surface:  #ffffff;
        --border:   #e2e8f0;
        --accent:   #0ea5e9;
        --accent2:  #0284c7;
        --text:     #0f172a;
        --muted:    #64748b;
        --user-bg:  #0ea5e9;
        --bot-bg:   #ffffff;
        --danger:   #ef4444;
        --success:  #22c55e;
    }

    /* ── Global ── */
    html, body, [data-testid="stAppViewContainer"] {
        background: var(--bg);
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: var(--text);
    }

    /* ── Hide Streamlit chrome ── */
    #MainMenu, footer, header { visibility: hidden; }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: var(--surface);
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] h1 {
        font-family: 'Instrument Serif', serif;
        font-style: italic;
        color: var(--accent);
        font-size: 1.6rem;
    }

    /* ── Chat container ── */
    .chat-wrapper {
        max-width: 800px;
        margin: 0 auto;
        padding: 1rem 0 6rem;
    }

    /* ── Message bubbles ── */
    .message-row {
        display: flex;
        gap: 12px;
        margin-bottom: 18px;
        align-items: flex-start;
    }
    .message-row.user { flex-direction: row-reverse; }

    .avatar {
        width: 36px; height: 36px;
        border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        font-size: 16px; flex-shrink: 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    .avatar.user { background: var(--user-bg); }
    .avatar.bot  { background: var(--surface); border: 1px solid var(--border); }

    .bubble {
        max-width: 72%;
        padding: 14px 18px;
        border-radius: 16px;
        font-size: 0.93rem;
        line-height: 1.65;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
    .bubble.user {
        background: var(--user-bg);
        color: #fff;
        border-bottom-right-radius: 4px;
    }
    .bubble.bot {
        background: var(--bot-bg);
        border: 1px solid var(--border);
        border-bottom-left-radius: 4px;
    }
    .bubble.bot code { background: #f1f5f9; padding: 1px 5px; border-radius: 4px; }

    /* ── Timestamp ── */
    .ts { font-size: 0.72rem; color: var(--muted); margin-top: 4px; padding: 0 4px; }

    /* ── Header banner ── */
    .header-banner {
        background: linear-gradient(135deg, #0ea5e9 0%, #0284c7 100%);
        color: white;
        padding: 1.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 24px rgba(14,165,233,0.25);
    }
    .header-banner h1 {
        font-family: 'Instrument Serif', serif;
        font-style: italic;
        font-size: 2rem;
        margin: 0 0 4px;
    }
    .header-banner p { margin: 0; opacity: 0.88; font-size: 0.9rem; }

    /* ── Upload area ── */
    .upload-card {
        background: var(--surface);
        border: 2px dashed var(--border);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        transition: border-color 0.2s;
    }

    /* ── Status pills ── */
    .pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 100px;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 2px 0;
    }
    .pill.green { background: #dcfce7; color: #15803d; }
    .pill.blue  { background: #e0f2fe; color: #0369a1; }
    .pill.red   { background: #fee2e2; color: #b91c1c; }

    /* ── Input box ── */
    .stChatInput { border-radius: 12px !important; }

    /* ── Buttons ── */
    div[data-testid="stButton"] > button {
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.85rem;
        transition: all 0.15s;
    }

    /* ── Disclaimer box ── */
    .disclaimer {
        background: #fef9ec;
        border-left: 4px solid #f59e0b;
        padding: 10px 14px;
        border-radius: 0 8px 8px 0;
        font-size: 0.82rem;
        color: #92400e;
        margin-top: 8px;
    }

    /* ── Welcome message ── */
    .welcome {
        text-align: center;
        padding: 3rem 1rem;
        color: var(--muted);
    }
    .welcome h2 {
        font-family: 'Instrument Serif', serif;
        font-style: italic;
        color: var(--text);
        margin-bottom: 0.5rem;
    }
    .welcome .chips { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; margin-top: 1.2rem; }
    .welcome .chip {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 100px;
        padding: 6px 16px;
        font-size: 0.82rem;
        cursor: pointer;
        transition: 0.15s;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────
#  Session state initialisation
# ─────────────────────────────────────────────

def init_session():
    if "rag" not in st.session_state:
        with st.spinner("Initialising RAG pipeline…"):
            st.session_state.rag = RAGPipeline()

    if "agent" not in st.session_state:
        st.session_state.agent = HealthcareAgent(st.session_state.rag)

    if "messages" not in st.session_state:
        st.session_state.messages = []   # [{"role": "user"|"assistant", "content": str, "time": str}]

    if "uploaded_files" not in st.session_state:
        st.session_state.uploaded_files = []   # list of filenames already processed


init_session()

# ─────────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("<h1>🏥 HealthRAG</h1>", unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#64748b;font-size:0.82rem;margin-top:-8px'>"
        "Powered by Ollama · LangGraph · FAISS</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    # ── Ollama status ────────────────────────
    st.markdown("**🔌 Ollama Status**")
    try:
        from langchain_ollama import ChatOllama
        llm = ChatOllama(model="llama3.2:latest", num_predict=1)
        llm.invoke("ping")
        st.markdown('<span class="pill green">● Connected</span>', unsafe_allow_html=True)
    except Exception:
        st.markdown('<span class="pill red">● Offline – start Ollama</span>', unsafe_allow_html=True)
        st.caption("Run:  `ollama serve`  in terminal")

    st.divider()

    # ── Document upload ──────────────────────
    st.markdown("**📄 Upload Medical Documents**")
    st.caption("Supported: PDF, TXT")

    uploaded = st.file_uploader(
        label="Drop files here",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded:
        for uf in uploaded:
            if uf.name not in st.session_state.uploaded_files:
                if is_supported_file(uf.name):
                    with st.spinner(f"Processing {uf.name}…"):
                        try:
                            path = save_uploaded_file(uf)
                            n_chunks = st.session_state.rag.add_documents(path)
                            st.session_state.uploaded_files.append(uf.name)
                            st.success(f"✅ {uf.name} → {n_chunks} chunks indexed")
                        except Exception as e:
                            st.error(f"❌ Failed: {e}")
                else:
                    st.warning(f"⚠️ {uf.name} is not supported.")

    # ── Indexed files list ───────────────────
    if st.session_state.uploaded_files:
        st.markdown("**📚 Indexed Documents**")
        for fn in st.session_state.uploaded_files:
            st.markdown(
                f'<span class="pill blue">📄 {fn}</span>',
                unsafe_allow_html=True,
            )

    st.divider()

    # ── Controls ─────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    with col2:
        if st.button("🔄 Reset All", use_container_width=True):
            st.session_state.messages = []
            st.session_state.uploaded_files = []
            st.session_state.rag.clear_index()
            st.rerun()

    st.divider()
    st.markdown(
        "<p style='font-size:0.75rem;color:#94a3b8;text-align:center'>"
        "⚕️ For educational use only.<br>Not a substitute for professional medical advice."
        "</p>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────
#  Main area
# ─────────────────────────────────────────────

# Header banner
st.markdown(
    """
    <div class="header-banner">
        <h1>Healthcare Assistant</h1>
        <p>Ask medical questions, upload patient documents, and get AI-powered insights — entirely on your local machine.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Chat container
chat_container = st.container()

with chat_container:
    if not st.session_state.messages:
        # Welcome / example prompts
        st.markdown(
            """
            <div class="welcome">
                <h2>How can I help you today?</h2>
                <p>Ask a medical question or upload a document and I'll analyse it for you.</p>
                <div class="chips">
                    <span class="chip">What are symptoms of diabetes?</span>
                    <span class="chip">Explain hypertension treatment</span>
                    <span class="chip">Summarise my uploaded report</span>
                    <span class="chip">What is a CBC blood test?</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        # Render conversation
        for msg in st.session_state.messages:
            role = msg["role"]
            content = msg["content"]
            ts = msg.get("time", "")

            if role == "user":
                st.markdown(
                    f"""
                    <div class="message-row user">
                        <div>
                            <div class="bubble user">{content}</div>
                            <div class="ts" style="text-align:right">{ts}</div>
                        </div>
                        <div class="avatar user">👤</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                # Render markdown in assistant bubble via st.markdown inside columns
                left, right = st.columns([0.06, 0.94])
                with left:
                    st.markdown(
                        '<div class="avatar bot" style="margin-top:4px">🏥</div>',
                        unsafe_allow_html=True,
                    )
                with right:
                    with st.container():
                        st.markdown(content)
                        if ts:
                            st.caption(ts)


# ─────────────────────────────────────────────
#  Chat input
# ─────────────────────────────────────────────

if prompt := st.chat_input("Type your medical question here…"):
    # Record user message
    ts = time.strftime("%H:%M")
    st.session_state.messages.append({"role": "user", "content": prompt, "time": ts})

    # Build plain chat history for the agent (no timestamps)
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]   # exclude current user turn
    ]

    # Show thinking indicator
    with st.spinner("🧠 Thinking…"):
        answer = st.session_state.agent.run(prompt, history)

    ts_bot = time.strftime("%H:%M")
    st.session_state.messages.append({"role": "assistant", "content": answer, "time": ts_bot})

    st.rerun()

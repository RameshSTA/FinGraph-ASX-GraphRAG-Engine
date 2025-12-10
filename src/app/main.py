"""
FinGraph AI Application Entry Point.

This module launches the Streamlit web application, serving as the user interface
for the FinGraph: ASX GraphRAG Engine. It handles:
1. UI Layout & Styling: Implements a custom Glassmorphism/SaaS design system.
2. State Management: Handles session state for chat history and landing page transitions.
3. Graph Interaction: Connects user queries to the backend Knowledge Graph engine.
"""
import os
import sys
import asyncio
import streamlit as st
from dotenv import load_dotenv

# Load local environment (for when you run on your laptop)
load_dotenv()

# --- BRIDGE CODE: CONNECT STREAMLIT SECRETS TO ENVIRONMENT ---
# This makes sure LlamaIndex/Groq can find your keys in the Cloud
required_keys = [
    "GROQ_API_KEY", 
    "NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", 
    "HF_TOKEN"
]

for key in required_keys:
    if key in st.secrets:
        os.environ[key] = st.secrets[key]

# --- Path Configuration ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.graph.engine import GraphEngine
from src.config import settings

# --- AsyncIO Fix ---
try:
    asyncio.get_event_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

# --- Page Config ---
st.set_page_config(
    page_title="FinGraph AI",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- MODERN UI DESIGN SYSTEM ---
def load_css():
    st.markdown("""
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
        
        <style>
            /* 1. GLOBAL RESET & TYPOGRAPHY */
            * {
                font-family: 'Inter', sans-serif !important;
            }
            .stApp {
                background-color: #020617; /* Slate-950 (Deep Modern Black) */
                color: #f8fafc;
            }
            header, footer, .stDeployButton {visibility: hidden;}

            /* 2. GLASSMORPHIC STICKY HEADER */
            .fixed-header {
                position: fixed;
                top: 0;
                left: 0;
                width: 100%;
                height: 64px;
                background: rgba(2, 6, 23, 0.85); /* Semi-transparent */
                backdrop-filter: blur(12px); /* Glass effect */
                border-bottom: 1px solid #1e293b;
                display: flex;
                align-items: center;
                justify-content: space-between;
                padding: 0 40px;
                z-index: 9999;
            }
            .brand-container {
                display: flex;
                align-items: center;
                gap: 12px;
            }
            .logo-text {
                font-size: 18px;
                font-weight: 700;
                background: linear-gradient(90deg, #60a5fa, #a78bfa);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                letter-spacing: -0.5px;
            }
            .status-badge {
                background: #172554;
                color: #60a5fa;
                font-size: 11px;
                font-weight: 600;
                padding: 4px 10px;
                border-radius: 20px;
                border: 1px solid #2563eb;
            }

            /* 3. CHAT BUBBLES (High Fidelity) */
            
            /* USER (Right) */
            div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {
                flex-direction: row-reverse;
                background-color: transparent;
                padding-right: 0px;
            }
            div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) div[data-testid="stMarkdownContainer"] {
                background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
                color: white;
                padding: 14px 20px;
                border-radius: 20px 20px 4px 20px;
                text-align: right;
                box-shadow: 0 4px 12px rgba(37, 99, 235, 0.2);
                border: 1px solid rgba(255,255,255,0.1);
            }

            /* AI (Left) */
            div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]) {
                background-color: transparent;
                padding-left: 0px;
            }
            div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]) div[data-testid="stMarkdownContainer"] {
                background-color: #1e293b; /* Slate-800 */
                color: #e2e8f0;
                padding: 16px 24px;
                border-radius: 20px 20px 20px 4px;
                border: 1px solid #334155;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                line-height: 1.6;
            }

            /* 4. LANDING PAGE HERO */
            .hero-container {
                text-align: center;
                padding-top: 15vh;
            }
            .hero-title {
                font-size: 64px;
                font-weight: 800;
                letter-spacing: -2px;
                margin-bottom: 16px;
                background: linear-gradient(135deg, #ffffff 0%, #94a3b8 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }
            .hero-subtitle {
                font-size: 20px;
                color: #94a3b8;
                font-weight: 400;
                max-width: 600px;
                margin: 0 auto 48px auto;
                line-height: 1.6;
            }
            .tech-stack {
                display: flex;
                justify-content: center;
                gap: 12px;
                margin-bottom: 40px;
            }
            .tech-pill {
                background: #0f172a;
                border: 1px solid #1e293b;
                padding: 6px 14px;
                border-radius: 8px;
                font-size: 12px;
                color: #64748b;
                font-weight: 600;
            }

            /* 5. INPUT & FORM POLISH */
            [data-testid="stForm"] {border: none; padding: 0;}
            div[data-testid="stTextInput"] > div > div {
                background-color: #0f172a;
                border: 1px solid #334155;
                border-radius: 16px;
                height: 56px;
                color: white;
                box-shadow: 0 10px 30px -5px rgba(0, 0, 0, 0.3);
                transition: all 0.2s ease;
            }
            div[data-testid="stTextInput"] > div > div:focus-within {
                border-color: #3b82f6;
                box-shadow: 0 0 0 4px rgba(59, 130, 246, 0.1);
            }
            
            /* Expander (Evidence) Styling */
            .streamlit-expanderHeader {
                background-color: #0f172a !important;
                border: 1px solid #1e293b;
                border-radius: 8px;
                color: #94a3b8 !important;
            }
        </style>
    """, unsafe_allow_html=True)

    # Sticky Header HTML
    st.markdown("""
        <div class="fixed-header">
            <div class="brand-container">
                <span class="logo-text">FinGraph: ASX GraphRAG Engine</span>
                <span class="status-badge">BETA v1.0</span>
            </div>
            <div style="width: 100px;"></div> 
        </div>
    """, unsafe_allow_html=True)

def generate_response(engine):
    """Generates AI response with detailed source evidence."""
    last_query = st.session_state.messages[-1]["content"]
    
    with st.chat_message("assistant"):
        with st.spinner("Processing GraphRAG Query..."):
            try:
                response = engine.query(last_query)
                st.markdown(str(response))
                
                # Update State
                st.session_state.messages.append({"role": "assistant", "content": str(response)})
                
                # Modern Evidence Card
                with st.expander("🔍 View Graph Analysis & Citations"):
                    if hasattr(response, 'source_nodes'):
                        for node in response.source_nodes:
                            topic = node.node.metadata.get('topic', 'General')
                            score = f"{node.score:.2f}" if node.score else "N/A"
                            st.markdown(f"**Context:** `{topic}` • **Confidence:** `{score}`")
                            st.info(node.node.get_content()[:280] + "...")
            except Exception as e:
                st.error(f"System Error: {e}")

def main():
    load_css()
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    @st.cache_resource
    def load_engine():
        return GraphEngine.get_instance()

    # --- LANDING PAGE (The "Recruiter Hook") ---
    if not st.session_state.messages:
        
        st.markdown("""
            <div class="hero-container">
                <div class="hero-title">FinGraph</div>
                <div class="hero-subtitle">
                    The <b>ASX GraphRAG Engine</b> for ASX 200.<br>
                    Powered by GraphRAG to uncover hidden financial relationships.
                </div>
                <div class="tech-stack">
                    <span class="tech-pill">⚡️ LlamaIndex</span>
                    <span class="tech-pill">🕸️ Neo4j Graph</span>
                    <span class="tech-pill">🐍 Python</span>
                    <span class="tech-pill">🧠 Transformer Models</span>
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            with st.form(key="landing_form", clear_on_submit=True):
                user_input = st.text_input("Query", placeholder="Start Your Questions...", label_visibility="collapsed")
                submitted = st.form_submit_button("Submit")
                st.markdown('<style>div[data-testid="stFormSubmitButton"] {display: none;}</style>', unsafe_allow_html=True)

        if submitted and user_input:
            st.session_state.messages.append({"role": "user", "content": user_input})
            st.rerun()

    # --- CHAT INTERFACE ---
    else:
        engine = load_engine()
        st.markdown("<div style='height: 80px;'></div>", unsafe_allow_html=True)

        for msg in st.session_state.messages:
            role = msg["role"]
            avatar = "👨‍💼" if role == "user" else "🧠"
            with st.chat_message(role, avatar=avatar):
                st.markdown(msg["content"])

        # Auto-Trigger for Landing Page Query
        if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
            generate_response(engine)
            st.rerun()

        # Follow-up Input
        if prompt := st.chat_input("Ask a follow-up question..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            st.rerun()

if __name__ == "__main__":
    main()
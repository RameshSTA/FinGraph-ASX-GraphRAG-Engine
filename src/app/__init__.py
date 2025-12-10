import sys
import os

# --- PROFESSIONAL PATH SETUP (CRITICAL FIX) ---
# This forces Python to look at the project root folder so it can find 'src'
# Logic: Get current file path -> go up 2 levels -> Add to system path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.append(project_root)
# -----------------------------------------------

import streamlit as st
import asyncio
from src.graph.engine import GraphEngine
from src.config import settings

# --- ASYNCIO EVENT LOOP FIX ---
# Streamlit runs on a separate thread which sometimes lacks an event loop.
# This ensures async libraries (like LlamaIndex/Groq) work correctly.
try:
    asyncio.get_event_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())
# ------------------------------

# Page Configuration
st.set_page_config(
    page_title=settings.APP_NAME, 
    layout="wide",
    initial_sidebar_state="expanded"
)

def main():
    # 1. Header & Title
    st.title(f"📊 {settings.APP_NAME}")
    st.markdown("### Autonomous Financial Knowledge Graph (BHP, CBA, RIO)")
    st.divider()

    # 2. Initialize Session State for Chat History
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # 3. Load the AI Engine (Cached Singleton)
    # We use st.cache_resource so we don't reload the heavy AI models on every click
    @st.cache_resource
    def load_ai():
        return GraphEngine.get_instance()

    with st.spinner("🚀 Booting Neural Core & Connecting to Neo4j..."):
        try:
            engine = load_ai()
        except Exception as e:
            st.error(f"❌ Critical System Failure: {e}")
            st.info("Tip: Check if your .env file is loaded and Neo4j is running.")
            st.stop()

    # 4. Render Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # 5. Handle User Input
    if prompt := st.chat_input("Ask about risks, revenue, or strategic goals..."):
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate Assistant Response
        with st.chat_message("assistant"):
            with st.spinner("🧠 Analyzing Knowledge Graph..."):
                try:
                    # Query the engine
                    response = engine.query(prompt)
                    st.markdown(str(response))
                    
                    # --- ENTERPRISE FEATURE: Explainability ---
                    # Show the user exactly which documents/nodes were used to answer
                    with st.expander("🔍 View Source Evidence (Compliance Trace)"):
                        if hasattr(response, 'source_nodes'):
                            for node in response.source_nodes:
                                # Get metadata safely
                                score = getattr(node, 'score', 0.0)
                                meta = node.node.metadata
                                topic = meta.get('topic', 'General')
                                sentiment = meta.get('sentiment_score', 0.0)
                                
                                st.markdown(f"**Relevance:** {score:.2f} | **Topic:** `{topic}` | **Sentiment:** `{sentiment:.2f}`")
                                st.caption(f"...{node.node.get_content()[:300]}...")
                                st.divider()
                        else:
                            st.info("Response generated from pure logic (no direct text match found).")
                    
                    # Add assistant response to history
                    st.session_state.messages.append({"role": "assistant", "content": str(response)})
                    
                except Exception as e:
                    st.error(f"Error processing query: {e}")

if __name__ == "__main__":
    main()
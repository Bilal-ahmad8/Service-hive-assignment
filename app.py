"""
AutoStream AI Agent -- Streamlit Web Interface
===============================================
A polished chat-based UI for the AutoStream conversational agent.
Run with:  streamlit run app.py
"""

import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage, AIMessage
from agent.graph import build_graph


def _get_text(content) -> str:
    """Extract plain text from message content (handles list-of-dict format)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and len(content) > 0:
        first = content[0]
        if isinstance(first, dict):
            return first.get("text", str(first))
        return str(first)
    return str(content)


# -- Page Configuration -------------------------------------------------------
st.set_page_config(
    page_title="AutoStream AI Assistant",
    page_icon="A",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# -- Custom CSS ---------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header */
    .header-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    }
    .header-container h1 {
        color: white;
        font-size: 1.8rem;
        font-weight: 700;
        margin: 0;
    }
    .header-container p {
        color: rgba(255,255,255,0.85);
        font-size: 0.95rem;
        margin: 0.3rem 0 0 0;
    }

    /* Status badges */
    .status-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 0.2rem;
    }
    .badge-intent {
        background: rgba(255,255,255,0.2);
        color: white;
    }

    /* Lead tracker */
    .lead-tracker {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        border: 1px solid rgba(102, 126, 234, 0.2);
    }
    .lead-tracker h4 {
        margin: 0 0 0.5rem 0;
        color: #4a5568;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .lead-field {
        display: flex;
        align-items: center;
        padding: 0.25rem 0;
        font-size: 0.9rem;
    }
    .lead-field .icon { margin-right: 0.5rem; }
    .lead-field .label { color: #718096; min-width: 75px; }
    .lead-field .value { color: #2d3748; font-weight: 500; }

    /* Success banner */
    .success-banner {
        background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);
        padding: 1rem 1.5rem;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 1rem;
        box-shadow: 0 4px 15px rgba(67, 233, 123, 0.3);
    }
    .success-banner h3 {
        color: #1a4731;
        margin: 0;
        font-size: 1.1rem;
    }
    .success-banner p {
        color: #276749;
        margin: 0.3rem 0 0 0;
        font-size: 0.85rem;
    }

    /* Chat input styling */
    .stChatInput {
        border-radius: 12px;
    }

    /* Hide default streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# -- Session State Initialization ---------------------------------------------
if "graph" not in st.session_state:
    with st.spinner("Initializing AutoStream AI Agent..."):
        st.session_state.graph = build_graph()

if "state" not in st.session_state:
    st.session_state.state = {
        "messages": [],
        "intent": "",
        "lead_info": {},
        "lead_captured": False,
    }

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# -- Header -------------------------------------------------------------------
st.markdown("""
<div class="header-container">
    <h1>AutoStream AI Assistant</h1>
    <p>Automated Video Editing for Content Creators &mdash; Powered by AI</p>
</div>
""", unsafe_allow_html=True)


# -- Sidebar: Lead Tracker ---------------------------------------------------
with st.sidebar:
    st.markdown("### Lead Tracker")

    lead_info = st.session_state.state.get("lead_info", {})
    captured = st.session_state.state.get("lead_captured", False)

    if captured:
        st.success("Lead Captured!")

    fields = [
        ("Name", lead_info.get("name")),
        ("Email", lead_info.get("email")),
        ("Platform", lead_info.get("platform")),
    ]

    for label, value in fields:
        col1, col2 = st.columns([1, 3])
        with col1:
            st.markdown(f"**{label}**")
        with col2:
            if value:
                st.markdown(f"[OK] {value}")
            else:
                st.markdown("*Pending*")

    st.markdown("---")
    st.markdown("### Last Intent")
    intent = st.session_state.state.get("intent", "---")
    intent_labels = {
        "greeting": "[Greeting]",
        "product_inquiry": "[Product Inquiry]",
        "high_intent": "[High Intent]",
    }
    st.markdown(f"**{intent_labels.get(intent, intent.replace('_', ' ').title() if intent else '---')}**")

    st.markdown("---")
    st.markdown(f"**Turns:** {len(st.session_state.chat_history) // 2}")

    if st.button("Reset Conversation"):
        st.session_state.state = {
            "messages": [],
            "intent": "",
            "lead_info": {},
            "lead_captured": False,
        }
        st.session_state.chat_history = []
        st.rerun()


# -- Lead Status Bar (Main Area) ---------------------------------------------
if st.session_state.state.get("lead_captured"):
    li = st.session_state.state.get("lead_info", {})
    st.markdown(f"""
    <div class="success-banner">
        <h3>Lead Captured Successfully!</h3>
        <p>{li.get('name', '')} | {li.get('email', '')} | {li.get('platform', '')}</p>
    </div>
    """, unsafe_allow_html=True)
elif lead_info:
    collected = [k for k in ("name", "email", "platform") if k in lead_info]
    st.markdown(f"""
    <div class="lead-tracker">
        <h4>Lead Collection Progress -- {len(collected)}/3 fields</h4>
    </div>
    """, unsafe_allow_html=True)


# -- Chat Display -------------------------------------------------------------
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# -- Chat Input ---------------------------------------------------------------
if user_input := st.chat_input("Type your message here..."):
    # Display user message
    st.session_state.chat_history.append({
        "role": "user",
        "content": user_input,
    })
    with st.chat_message("user"):
        st.markdown(user_input)

    # Add to LangGraph state
    st.session_state.state["messages"].append(HumanMessage(content=user_input))

    # Invoke the agent
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = st.session_state.graph.invoke(st.session_state.state)
            st.session_state.state = result

            ai_message = _get_text(result["messages"][-1].content)
            st.markdown(ai_message)

    # Save to chat history
    st.session_state.chat_history.append({
        "role": "assistant",
        "content": ai_message,
    })

    # Rerun to update sidebar
    st.rerun()

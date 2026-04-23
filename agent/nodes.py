"""
Node functions for the AutoStream AI Agent LangGraph workflow.
Each node handles a specific step in the conversation pipeline:
  - Intent classification
  - Greeting responses
  - RAG-powered product queries
  - Lead qualification and capture
"""

import json
import os
# [LIMIT EXHAUSTED] Google Gemini API limit exhausted — switched to OpenRouter
# from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from .state import AgentState
from .rag import KnowledgeBase
from .tools import mock_lead_capture
from .prompts import (
    INTENT_CLASSIFICATION_PROMPT,
    GREETING_PROMPT,
    RAG_QUERY_PROMPT,
    LEAD_EXTRACTION_PROMPT,
    LEAD_COLLECTION_PROMPT,
    LEAD_SUCCESS_PROMPT,
)

# -- Shared Resources --------------------------------------------------------
# Initialize LLM and knowledge base once (reused across all node calls)

# [LIMIT EXHAUSTED] Google Gemini API limit exhausted — switched to OpenRouter
# llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.7)

llm = ChatOpenAI(
    model="google/gemini-2.5-flash-lite",
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0.7,
)
kb = KnowledgeBase()


# ── Helpers ──────────────────────────────────────────────────────────────────
def _extract_text(response) -> str:
    """
    Safely extract the text string from a Gemini LLM response.
    Handles both formats:
      - Plain string: response.content = "hello"
      - List of parts: response.content = [{'type': 'text', 'text': 'hello', ...}]
    """
    content = response.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list) and len(content) > 0:
        first = content[0]
        if isinstance(first, dict):
            return first.get("text", "").strip()
        return str(first).strip()
    return str(content).strip()


def _format_history(messages: list, last_n: int = 8) -> str:
    """Format the last N messages into a readable conversation string."""
    history_lines = []
    for m in messages[-last_n:]:
        role = "User" if isinstance(m, HumanMessage) else "Agent"
        # Handle content that may be a list (from Gemini) or a string
        text = m.content
        if isinstance(text, list):
            text = text[0].get("text", "") if isinstance(text[0], dict) else str(text[0])
        history_lines.append(f"{role}: {text}")
    return "\n".join(history_lines)


# ── Node: Intent Classification ─────────────────────────────────────────────
def classify_intent(state: AgentState) -> dict:
    """
    Classify the intent of the user's latest message.
    Returns only the updated intent field — does NOT add any messages.
    """
    messages = state["messages"]
    last_message = messages[-1].content
    lead_info = state.get("lead_info", {})

    prompt = INTENT_CLASSIFICATION_PROMPT.format(
        message=last_message,
        history=_format_history(messages),
        lead_info=json.dumps(lead_info) if lead_info else "None",
    )

    response = llm.invoke([HumanMessage(content=prompt)])
    raw_content = _extract_text(response)
    intent = raw_content.strip().lower().replace('"', "").replace("'", "")

    # Validate — fall back to product_inquiry if unrecognized
    if intent not in ("greeting", "product_inquiry", "high_intent"):
        intent = "product_inquiry"

    print(f"   [INTENT] Detected: {intent}")
    return {"intent": intent}


# ── Node: Greeting ───────────────────────────────────────────────────────────
def handle_greeting(state: AgentState) -> dict:
    """Respond to casual greetings with a warm welcome."""
    last_message = state["messages"][-1].content

    prompt = GREETING_PROMPT.format(message=last_message)
    response = llm.invoke([HumanMessage(content=prompt)])

    return {"messages": [AIMessage(content=_extract_text(response))]}


# ── Node: Product / Pricing Query (RAG) ─────────────────────────────────────
def handle_query(state: AgentState) -> dict:
    """Answer product questions using RAG-powered knowledge retrieval."""
    messages = state["messages"]
    last_message = messages[-1].content

    # Retrieve relevant context from the knowledge base
    context = kb.retrieve(last_message)

    prompt = RAG_QUERY_PROMPT.format(
        context=context,
        history=_format_history(messages),
        message=last_message,
    )

    response = llm.invoke([HumanMessage(content=prompt)])
    return {"messages": [AIMessage(content=_extract_text(response))]}


# ── Node: Lead Qualification & Capture ───────────────────────────────────────
def handle_lead(state: AgentState) -> dict:
    """
    Handle high-intent users:
    1. Extract any provided lead details from the message.
    2. If all details collected → call mock_lead_capture().
    3. Otherwise → ask for the next missing detail.
    """
    messages = state["messages"]
    last_message = messages[-1].content
    lead_info = dict(state.get("lead_info", {}))  # mutable copy

    # ── Step 1: Try to extract details from the current message ──────────
    extraction_prompt = LEAD_EXTRACTION_PROMPT.format(
        message=last_message,
        history=_format_history(messages),
    )

    extraction_response = llm.invoke([HumanMessage(content=extraction_prompt)])
    raw = _extract_text(extraction_response)

    # Clean markdown code fences if present
    raw = raw.replace("```json", "").replace("```", "").strip()

    try:
        extracted = json.loads(raw)
        for key in ("name", "email", "platform"):
            value = extracted.get(key)
            if value and str(value).lower() not in ("null", "none", ""):
                lead_info[key] = str(value)
    except (json.JSONDecodeError, AttributeError):
        pass  # extraction failed — continue with what we have

    # ── Step 2: Check what's still missing ───────────────────────────────
    missing = [k for k in ("name", "email", "platform") if k not in lead_info]

    if not missing:
        # ── All info collected → execute lead capture tool ───────────────
        result = mock_lead_capture(
            name=lead_info["name"],
            email=lead_info["email"],
            platform=lead_info["platform"],
        )

        prompt = LEAD_SUCCESS_PROMPT.format(
            name=lead_info["name"],
            email=lead_info["email"],
            platform=lead_info["platform"],
        )
        response = llm.invoke([HumanMessage(content=prompt)])

        return {
            "messages": [AIMessage(content=_extract_text(response))],
            "lead_info": lead_info,
            "lead_captured": True,
        }

    else:
        # ── Ask for the next missing field ───────────────────────────────
        field_instructions = {
            "name": "Ask for the user's name in a friendly, conversational way.",
            "email": (
                f"The user's name is {lead_info.get('name', 'unknown')}. "
                "Now ask for their email address so you can set up their account."
            ),
            "platform": (
                f"You know the user's name ({lead_info.get('name', '')}) and "
                f"email ({lead_info.get('email', '')}). Ask which content creation "
                "platform they primarily use (YouTube, Instagram, TikTok, etc.)."
            ),
        }

        next_field = missing[0]

        prompt = LEAD_COLLECTION_PROMPT.format(
            history=_format_history(messages),
            lead_info=json.dumps(lead_info) if lead_info else "None yet",
            missing_fields=", ".join(missing),
            field_instruction=field_instructions[next_field],
            message=last_message,
        )

        response = llm.invoke([HumanMessage(content=prompt)])

        return {
            "messages": [AIMessage(content=_extract_text(response))],
            "lead_info": lead_info,
        }

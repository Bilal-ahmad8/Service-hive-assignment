"""
LangGraph workflow definition for the AutoStream AI Agent.

Graph Structure:
  START → classify_intent → (conditional routing) → handler → END

Routing Logic:
  - "greeting"        → handle_greeting
  - "product_inquiry"  → handle_query  (RAG-powered)
  - "high_intent"      → handle_lead   (lead collection + tool execution)
"""

from langgraph.graph import StateGraph, END
from .state import AgentState
from .nodes import classify_intent, handle_greeting, handle_query, handle_lead


def _route_by_intent(state: AgentState) -> str:
    """Route to the appropriate handler node based on classified intent."""
    intent = state.get("intent", "product_inquiry")

    if intent == "greeting":
        return "handle_greeting"
    elif intent == "high_intent":
        return "handle_lead"
    else:
        return "handle_query"


def build_graph():
    """
    Construct and compile the LangGraph state machine.

    Returns:
        A compiled LangGraph that can be invoked with an AgentState dict.
    """
    workflow = StateGraph(AgentState)

    # ── Register Nodes ───────────────────────────────────────────────────
    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node("handle_greeting", handle_greeting)
    workflow.add_node("handle_query", handle_query)
    workflow.add_node("handle_lead", handle_lead)

    # ── Entry Point ──────────────────────────────────────────────────────
    workflow.set_entry_point("classify_intent")

    # ── Conditional Routing ──────────────────────────────────────────────
    workflow.add_conditional_edges(
        "classify_intent",
        _route_by_intent,
        {
            "handle_greeting": "handle_greeting",
            "handle_query": "handle_query",
            "handle_lead": "handle_lead",
        },
    )

    # ── Terminal Edges ───────────────────────────────────────────────────
    workflow.add_edge("handle_greeting", END)
    workflow.add_edge("handle_query", END)
    workflow.add_edge("handle_lead", END)

    return workflow.compile()

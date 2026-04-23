"""
State schema for the AutoStream AI Agent.
Defines the conversation state managed by LangGraph.
"""

from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    State object for the AutoStream conversational agent.

    Attributes:
        messages: Conversation history managed by LangGraph's add_messages reducer.
                  Automatically appends new messages to the existing list.
        intent: The classified intent of the current user message.
                One of: "greeting", "product_inquiry", "high_intent"
        lead_info: Dictionary holding collected lead details.
                   Keys: "name", "email", "platform"
        lead_captured: Boolean flag indicating whether the lead has been
                       successfully captured via the mock API.
    """
    messages: Annotated[list, add_messages]
    intent: str
    lead_info: dict
    lead_captured: bool

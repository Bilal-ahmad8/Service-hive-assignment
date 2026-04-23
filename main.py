"""
AutoStream AI Agent -- CLI Interface
====================================
Interactive terminal-based conversational agent powered by LangGraph.
Handles product queries via RAG, detects high-intent users, and captures leads.

Usage:
    python main.py
"""

import os
from dotenv import load_dotenv

# Load environment variables before any other imports
load_dotenv()

from langchain_core.messages import HumanMessage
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


def print_banner():
    """Display the welcome banner."""
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║          🎬  AutoStream AI Assistant  🎬               ║")
    print("║    Automated Video Editing for Content Creators         ║")
    print("╠══════════════════════════════════════════════════════════╣")
    print("║  Ask me about:                                          ║")
    print("║    • Pricing plans (Basic & Pro)                        ║")
    print("║    • Features & capabilities                            ║")
    print("║    • Getting started with AutoStream                    ║")
    print("╠══════════════════════════════════════════════════════════╣")
    print("║  Type 'quit' or 'exit' to end the conversation.        ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()


def main():
    print_banner()

    # Build the LangGraph agent
    print("[*] Initializing agent...")
    graph = build_graph()
    print("[OK] Agent ready! Start chatting below.\n")

    # Initialize conversation state
    state = {
        "messages": [],
        "intent": "",
        "lead_info": {},
        "lead_captured": False,
    }

    turn_count = 0

    while True:
        # Get user input
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye! Thanks for chatting with AutoStream.")
            break

        if user_input.lower() in ("quit", "exit", "bye", "q"):
            print("\nThank you for chatting with AutoStream! Goodbye!")
            break

        if not user_input:
            continue

        turn_count += 1

        # Add user message to state
        state["messages"].append(HumanMessage(content=user_input))

        # Invoke the LangGraph agent
        result = graph.invoke(state)
        state = result

        # Display the agent's response
        ai_message = state["messages"][-1]
        print(f"\nAutoStream: {_get_text(ai_message.content)}\n")

        # Check if lead was captured
        if state.get("lead_captured"):
            print("-" * 55)
            print("[SUCCESS] Lead capture complete! The conversation can continue")
            print("          or you can type 'quit' to exit.")
            print("-" * 55)
            print()

    # Print session summary
    print(f"\n[SUMMARY] Session: {turn_count} conversation turns")
    if state.get("lead_captured"):
        li = state.get("lead_info", {})
        print(f"   Lead captured: {li.get('name', 'N/A')} ({li.get('email', 'N/A')})")
    else:
        print("   No lead was captured in this session.")
    print()


if __name__ == "__main__":
    main()

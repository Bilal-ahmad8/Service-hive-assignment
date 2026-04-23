# AutoStream -- Social-to-Lead Agentic Workflow

An AI-powered conversational agent for **AutoStream**, a fictional SaaS product that provides automated video editing tools for content creators. The agent handles product queries, identifies high-intent users, and captures qualified leads through natural conversation.

> **Built for:** ServiceHive ML Intern Assignment  
> **Project:** Social-to-Lead Agentic Workflow (Inflx)

---

## Features

| Capability | Description |
|---|---|
| **Intent Detection** | Classifies user messages into *greeting*, *product inquiry*, or *high-intent lead* |
| **RAG-Powered Q&A** | Answers pricing & feature questions from a local knowledge base using FAISS vector search |
| **Lead Capture** | Progressively collects name, email, and platform from interested users |
| **Tool Execution** | Calls `mock_lead_capture()` only after all 3 fields are collected |
| **State Management** | Retains full conversation context across 5-6+ turns via LangGraph state |
| **Web UI** | Polished Streamlit chat interface with live lead tracking sidebar |

---

## Project Structure

```
├── agent/
│   ├── __init__.py        # Package init
│   ├── graph.py           # LangGraph workflow definition
│   ├── state.py           # State schema (TypedDict)
│   ├── nodes.py           # Node functions (intent, RAG, lead capture)
│   ├── rag.py             # RAG pipeline (FAISS + HuggingFace Embeddings)
│   ├── tools.py           # mock_lead_capture() tool
│   └── prompts.py         # All prompt templates
├── knowledge_base/
│   └── autostream_kb.md   # Product knowledge base (pricing, features, policies)
├── main.py                # CLI chat interface
├── app.py                 # Streamlit web interface
├── requirements.txt       # Python dependencies
├── .env.example           # Environment variable template
├── .gitignore
└── README.md
```

---

## How to Run Locally

### Prerequisites
- Python 3.9+
- An OpenRouter API key ([Get one here](https://openrouter.ai/keys))

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/autostream-agent.git
cd autostream-agent

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up your API key
copy .env.example .env      # Windows
# cp .env.example .env      # macOS/Linux
# Then edit .env and add your OPENROUTER_API_KEY
```

### Run the CLI Agent

```bash
python main.py
```

### Run the Streamlit Web UI

```bash
streamlit run app.py
```

---

## Architecture Explanation

This agent is built using **LangGraph**, chosen for its explicit state machine architecture that maps directly to the assignment's requirements. Unlike simple chain-based approaches, LangGraph provides:

1. **Declarative Graph Structure** -- The conversation flow is modeled as a directed graph with four nodes: `classify_intent` (entry), `handle_greeting`, `handle_query` (RAG), and `handle_lead` (lead capture). Conditional edges route each message to the appropriate handler based on classified intent, making the logic transparent and debuggable.

2. **Built-in State Management** -- LangGraph's `AgentState` (a `TypedDict`) persists the full conversation history, current intent, collected lead fields, and capture status across all turns. The `add_messages` reducer automatically manages message accumulation, ensuring the agent retains context over 5-6+ conversation turns without manual bookkeeping.

3. **Clean Separation of Concerns** -- Each capability (intent detection, RAG retrieval, lead collection, tool execution) is isolated in its own node function, enabling independent testing and iteration. The RAG pipeline uses FAISS with HuggingFace's `all-MiniLM-L6-v2` model to index the knowledge base into semantic chunks, while lead collection progressively extracts user details using structured JSON extraction before triggering the `mock_lead_capture()` tool only when all three fields are confirmed.

This architecture mirrors how production-grade agents (like Inflx) would operate -- a state machine orchestrating specialized sub-tasks with memory persistence.

---

## WhatsApp Deployment via Webhooks

To integrate this agent with WhatsApp, I would use the **WhatsApp Business API** (via Meta Cloud API) with a webhook-based architecture:

### Architecture

```
User (WhatsApp) -> Meta Cloud API -> Webhook Endpoint -> Agent -> Response -> Meta API -> User
```

### Implementation Steps

1. **Webhook Server** -- Deploy a FastAPI/Flask server with two endpoints:
   - `GET /webhook` -- Handles Meta's verification challenge (hub.verify_token, hub.challenge)
   - `POST /webhook` -- Receives incoming messages as JSON payloads from Meta

2. **Message Processing** -- On receiving a POST webhook:
   - Parse the incoming message payload to extract sender's phone number and message text
   - Use the phone number as a session key to load/create the user's `AgentState` from a persistent store (Redis or PostgreSQL)
   - Invoke the LangGraph agent with the loaded state
   - Save the updated state back to the store

3. **Response Delivery** -- Send the agent's response back via Meta's `messages` API endpoint (`POST https://graph.facebook.com/v18.0/{phone_number_id}/messages`) with the appropriate access token

4. **State Persistence** -- Replace in-memory state with a database-backed store (Redis for fast session lookup or PostgreSQL for durability) keyed by phone number, enabling stateful multi-turn conversations across webhook calls

5. **Deployment** -- Host the webhook server on a cloud platform (AWS Lambda + API Gateway, or a containerized service on Railway/Render) with HTTPS, and register the webhook URL in the Meta Developer Console

This approach ensures each WhatsApp user gets a persistent, stateful conversation experience identical to the CLI/web demo.

---

## Demo Video

The demo video showcases:
1. Agent answering a pricing question (RAG retrieval)
2. Agent detecting high-intent signals
3. Agent collecting user details (name, email, platform)
4. Successful lead capture via `mock_lead_capture()` tool

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.9+ |
| Agent Framework | LangGraph (LangChain) |
| LLM | Google Gemini 2.0 Flash (via OpenRouter) |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` (local) |
| Vector Store | FAISS (local) |
| Web UI | Streamlit |
| State Management | LangGraph `AgentState` with `add_messages` reducer |

---

## License

This project is submitted as part of the ServiceHive ML Intern technical assignment.

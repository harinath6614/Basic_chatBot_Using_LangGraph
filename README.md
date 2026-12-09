# Building AI Chatbots with LangGraph

A hands-on, notebook-first learning repository for building AI chatbots with [LangGraph](https://langchain-ai.github.io/langgraph/). Each numbered folder is a self-contained project/lesson that introduces one building block of an agentic chatbot, starting from the smallest possible graph and layering on capability from there.

The repository is managed with [uv](https://docs.astral.sh/uv/) and targets **Python 3.14**.

---

## What's inside

| Folder | Topic | Status |
| --- | --- | --- |
| [`1-Basic_chat_bot/`](1-Basic_chat_bot/) | A minimal chat graph built with the LangGraph Graph API and a Groq-hosted model | ✅ Complete |
| `src/building_ai_chatbot_with_langgraph/` | Python package scaffold created by `uv init` (placeholder, not used by the notebooks) | — |

Each project lives in its own folder with its own notebook, so lessons can be read and run independently.

---

## Tech stack

| Tool | Role in this repo |
| --- | --- |
| **LangGraph** | Graph/state machine runtime — `StateGraph`, `START`, `END`, `add_messages` |
| **LangChain** | Model abstraction layer — `init_chat_model`, message handling |
| **langchain-groq** | `ChatGroq` integration for [Groq](https://groq.com/) inference |
| **LangSmith** | Optional tracing/observability for runs |
| **python-dotenv** | Loads API keys from `.env` into the environment |
| **Jupyter / ipykernel** | Runs the lesson notebooks |

---

## Requirements

- **Python 3.14+** (see `.python-version` and `requires-python` in `pyproject.toml`)
- **uv** — recommended, since the repo ships a `pyproject.toml` + `uv.lock`
- A **Groq API key** — https://console.groq.com/keys

If you prefer not to use uv, a plain `requirements.txt` is included with the same core dependencies.

---

## Setup

### 1. Install dependencies

With uv (recommended):

```bash
uv sync
```

Or with pip:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv/Scripts/activate
pip install -r requirements.txt
```

`uv.lock` is the pinned source of truth for the environment; `requirements.txt` mirrors the core dependencies for pip users.

### 2. Configure environment variables

Each project folder has its own `.env` file. For the basic chatbot, create or edit `1-Basic_chat_bot/.env`:

```env
GROQ_API_KEY=your_groq_api_key_here

# Optional — enables LangSmith tracing
LANGSMITH_API_KEY=your_langsmith_api_key_here
LANGSMITH_TRACING=true
```

> **Do not commit `.env` files.** Keep them local; they contain secrets.

### 3. Run a notebook

```bash
uv run jupyter lab
```

Then open `1-Basic_chat_bot/basicchatbot.ipynb` and run the cells top to bottom. The notebook registers its own kernel (`Building AI Chatbot With Langgraph`), so make sure that kernel is selected.

---

## Project 1 — Basic Chatbot

**Notebook:** [`1-Basic_chat_bot/basicchatbot.ipynb`](1-Basic_chat_bot/basicchatbot.ipynb)

This is the smallest useful LangGraph application: a graph with a single node that forwards the conversation to an LLM and returns its reply. It demonstrates the core workflow you will reuse in every later project.

### The graph

```
START ──▶ llmchatbot ──▶ END
```

### Step 1 — Define the state

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

class State(TypedDict):
    # `add_messages` is a reducer: it appends new messages
    # to the list instead of overwriting it.
    messages: Annotated[list, add_messages]
```

The reducer is the important part — it is what gives the chatbot its memory across turns.

### Step 2 — Load the API key

```python
from dotenv import load_dotenv
load_dotenv()   # reads 1-Basic_chat_bot/.env
```

### Step 3 — Create the model

The notebook shows both supported ways of instantiating the same model:

```python
# 1) Provider-specific class
from langchain_groq import ChatGroq
llm = ChatGroq(model="qwen/qwen3.8-27b")

# 2) Provider-agnostic factory
from langchain.chat_models import init_chat_model
llm = init_chat_model("groq:qwen/qwen3.8-27b")
```

The second form returns the same `ChatGroq` object; it is handy when you want to swap providers by changing one string.

### Step 4 — Define the node

```python
def chatbot(state: State):
    return {"messages": [llm.invoke(state["messages"])]}
```

`llm.invoke()` sends the current message list to the model and returns an AI message, which the reducer appends to `state["messages"]`.

### Step 5 — Wire and compile the graph

```python
graph_builder = StateGraph(State)
graph_builder.add_node("llmchatbot", chatbot)
graph_builder.add_edge(START, "llmchatbot")
graph_builder.add_edge("llmchatbot", END)
graph = graph_builder.compile()
```

### Step 6 — Visualize (optional)

```python
from IPython.display import Image, display
display(Image(graph.get_graph().draw_mermaid_png()))
```

Requires network access, since the Mermaid diagram is rendered remotely; the notebook wraps it in `try/except` so it fails silently offline.

### Step 7 — Invoke the chatbot

```python
response = graph.invoke({
    "messages": [("user", "Hi, How are you")]
})
print(response["messages"][-1].content)
```

Or stream the output node by node:

```python
for event in graph.stream({"messages": "hi buddy, explain agentic AI"}):
    for value in event.values():
        print(value["messages"][-1].content)
```

---

## Key concepts covered

| Concept | Where it shows up |
| --- | --- |
| **State** | `State(TypedDict)` — the shared data passed between nodes |
| **Reducer** | `Annotated[list, add_messages]` — merge rule for a state key |
| **Node** | A plain Python function that reads state and returns a state update |
| **Edge** | `START → node → END` — control flow between nodes |
| **Compile** | `graph_builder.compile()` — validates the graph and returns a runnable |
| **Invoke vs. stream** | Full result at once vs. incremental events per node |

---

## Requirements files

- **`pyproject.toml`** — project metadata, dependencies, and the `uv_build` backend. The `requires-python` value is `>=3.14`.
- **`uv.lock`** — the fully pinned dependency graph produced by `uv lock` / `uv sync`.
- **`requirements.txt`** — a flat list of the core packages for users who install with pip.

After adding a dependency, update both: `uv add <package>` (which updates `pyproject.toml` and the lock file), then refresh `requirements.txt`.

---

## Adding a new project

1. Create a new numbered folder, e.g. `2-.../`.
2. Add a notebook and its own `.env` (never commit it).
3. Document the lesson at the top of the notebook in a markdown cell.
4. Add a row to the **What's inside** table in this README.

---

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| `load_dotenv()` returns `False` | No `.env` file, or it is not in the notebook's working directory |
| Authentication / 401 errors from the model | `GROQ_API_KEY` missing or invalid |
| Graph image cell prints nothing | No network access to render the Mermaid PNG (safe to ignore) |
| `ValueError` / no messages returned | The state key must be `messages`; check the `State` definition and the `add_messages` annotation |

---

## Author

**harinath6614** — harinath.kota2005@gmail.com

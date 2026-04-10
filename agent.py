# ─────────────────────────────────────────────
#  agent.py  –  Agentic RAG workflow (LangGraph)
# ─────────────────────────────────────────────
"""
Multi-agent pipeline using LangGraph:

  ┌──────────────┐
  │  RouterAgent │  decides: "direct" or "retrieval"
  └──────┬───────┘
         │
   ┌─────┴──────┐
   ▼            ▼
DirectAgent   RetrieverAgent
   │            │
   └────────────┘
         │
   ResponseAgent  (formats final answer + disclaimer)
"""

import json
from typing import Any, Dict, List, Optional, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, StateGraph

from rag_pipeline import RAGPipeline
from utils import add_medical_disclaimer, format_sources, is_medical_query, logger

# ─────────────────────────────────────────────
#  LLM
# ─────────────────────────────────────────────

def _get_llm(temperature: float = 0.2) -> ChatOllama:
    return ChatOllama(
        model="llama3.2:latest",
        temperature=temperature,
        num_predict=1024,
    )


# ─────────────────────────────────────────────
#  Graph state
# ─────────────────────────────────────────────

class AgentState(TypedDict):
    query: str
    chat_history: List[Dict[str, str]]   # [{"role": ..., "content": ...}]
    route: str                            # "direct" | "retrieval"
    retrieved_docs: List[Any]
    context: str
    response: str
    sources: str


# ─────────────────────────────────────────────
#  Node: Router
# ─────────────────────────────────────────────

ROUTER_SYSTEM = """You are a routing agent for a Healthcare Assistant.
Decide whether the user's query requires document retrieval or can be answered directly.

Reply with ONLY a JSON object – no extra text:
{{"route": "retrieval"}}   ← when the query asks about uploaded medical documents,
                              specific patient info, or clinical details in files
{{"route": "direct"}}      ← for general knowledge, greetings, or questions
                              that don't need document context
"""

def router_node(state: AgentState) -> AgentState:
    """Classifies the query and sets state['route']."""
    llm = _get_llm(temperature=0.0)
    messages = [
        SystemMessage(content=ROUTER_SYSTEM),
        HumanMessage(content=state["query"]),
    ]
    response = llm.invoke(messages)
    raw = response.content.strip()

    try:
        decision = json.loads(raw)
        route = decision.get("route", "direct")
    except Exception:
        # If JSON parsing fails, fall back gracefully
        route = "retrieval" if "retrieval" in raw.lower() else "direct"

    logger.info(f"Router decision → {route}")
    return {**state, "route": route}


# ─────────────────────────────────────────────
#  Node: Retriever Agent
# ─────────────────────────────────────────────

def retriever_node(state: AgentState, rag: RAGPipeline) -> AgentState:
    """Fetches relevant document chunks from FAISS."""
    docs = rag.similarity_search(state["query"], k=4)
    context = "\n\n".join(d.page_content for d in docs)
    sources = format_sources(docs)
    logger.info(f"Retrieved {len(docs)} chunks.")
    return {**state, "retrieved_docs": docs, "context": context, "sources": sources}


# ─────────────────────────────────────────────
#  Node: Direct Answer Agent
# ─────────────────────────────────────────────

DIRECT_SYSTEM = """You are a knowledgeable and empathetic Healthcare Assistant.
Answer the user's question accurately using your general medical knowledge.
Be concise, clear, and compassionate.
If you are unsure, say so honestly rather than guessing.
"""

def direct_node(state: AgentState) -> AgentState:
    """Answers directly without document retrieval."""
    llm = _get_llm()
    messages = _build_messages(DIRECT_SYSTEM, state["query"], state["chat_history"])
    response = llm.invoke(messages)
    return {**state, "response": response.content, "sources": ""}


# ─────────────────────────────────────────────
#  Node: RAG Answer Agent
# ─────────────────────────────────────────────

RAG_SYSTEM = """You are a Healthcare Assistant with access to uploaded medical documents.
Use the provided context to answer the user's question accurately.
If the context does not contain enough information, say so and use your general knowledge as a supplement.
Always be factual, empathetic, and concise.

Context from documents:
{context}
"""

def rag_answer_node(state: AgentState) -> AgentState:
    """Generates an answer grounded in retrieved context."""
    llm = _get_llm()
    system_prompt = RAG_SYSTEM.format(context=state["context"] or "No context available.")
    messages = _build_messages(system_prompt, state["query"], state["chat_history"])
    response = llm.invoke(messages)
    return {**state, "response": response.content}


# ─────────────────────────────────────────────
#  Node: Response Formatter
# ─────────────────────────────────────────────

def response_formatter_node(state: AgentState) -> AgentState:
    """Appends disclaimer if query is medical; appends sources if any."""
    answer = state["response"]

    if is_medical_query(state["query"]):
        answer = add_medical_disclaimer(answer)

    if state.get("sources"):
        answer += state["sources"]

    return {**state, "response": answer}


# ─────────────────────────────────────────────
#  Routing logic (LangGraph conditional edge)
# ─────────────────────────────────────────────

def _route_decision(state: AgentState) -> str:
    return state["route"]


# ─────────────────────────────────────────────
#  Graph builder
# ─────────────────────────────────────────────

def _build_messages(system: str, query: str, history: List[Dict]) -> list:
    """Convert stored chat history + current query into LangChain messages."""
    msgs = [SystemMessage(content=system)]
    for turn in history[-6:]:   # keep last 3 exchanges (6 messages) for context
        if turn["role"] == "user":
            msgs.append(HumanMessage(content=turn["content"]))
        else:
            msgs.append(AIMessage(content=turn["content"]))
    msgs.append(HumanMessage(content=query))
    return msgs


class HealthcareAgent:
    """
    Orchestrates the full LangGraph multi-agent pipeline.
    Single public method: run(query, chat_history) → str
    """

    def __init__(self, rag_pipeline: RAGPipeline):
        self.rag = rag_pipeline
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(AgentState)

        # ── Add nodes ──────────────────────────
        workflow.add_node("router", router_node)
        workflow.add_node("retriever", lambda s: retriever_node(s, self.rag))
        workflow.add_node("direct_answer", direct_node)
        workflow.add_node("rag_answer", rag_answer_node)
        workflow.add_node("formatter", response_formatter_node)

        # ── Edges ──────────────────────────────
        workflow.set_entry_point("router")

        workflow.add_conditional_edges(
            "router",
            _route_decision,
            {
                "retrieval": "retriever",
                "direct":    "direct_answer",
            },
        )

        workflow.add_edge("retriever",    "rag_answer")
        workflow.add_edge("rag_answer",   "formatter")
        workflow.add_edge("direct_answer","formatter")
        workflow.add_edge("formatter",    END)

        return workflow.compile()

    def run(self, query: str, chat_history: Optional[List[Dict]] = None) -> str:
        """
        Run the agent pipeline and return the final response string.
        Falls back gracefully if the vector store has no documents yet.
        """
        if chat_history is None:
            chat_history = []

        initial_state: AgentState = {
            "query":         query,
            "chat_history":  chat_history,
            "route":         "direct",
            "retrieved_docs": [],
            "context":       "",
            "response":      "",
            "sources":       "",
        }

        # If no docs uploaded, skip retrieval regardless of router decision
        if not self.rag.has_documents():
            initial_state["route"] = "direct"

        try:
            final_state = self.graph.invoke(initial_state)
            return final_state["response"]
        except Exception as e:
            logger.error(f"Agent pipeline error: {e}", exc_info=True)
            return (
                "⚠️ I encountered an error while processing your request. "
                "Please ensure **Ollama** is running and the model is pulled.\n\n"
                f"Error details: `{e}`"
            )

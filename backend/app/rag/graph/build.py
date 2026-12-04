"""Assemble the StateGraph.

  START -> route_question -+-> direct_reply -------------------------------+
                           +-> contextualize -+                            |
                           +-> decompose -----+-> retrieve (parallel) -> grade_documents
                           +-> retrieve ------+                            |  enough relevant -> generate
                                         ^                                 |  too few, retries left -> rewrite_query -> retrieve
                                         +---------------------------------+  too few, no retries -> abstain
  generate -> check_grounding -> (grounded | regeneration limit) -> finalize -> END ; abstain/direct_reply -> finalize
"""
from functools import lru_cache

from app.rag.graph.edges import (after_route, generate_target, grade_target, grounding_target, send_retrievals)
from app.rag.graph.llm import Deps, default_deps
from app.rag.graph.nodes import Nodes, RetrievePayload
from app.rag.graph.state import AgentState

NODES = ["route_question", "direct_reply", "contextualize", "decompose", "prepare_clarification", "ask_clarification",
         "grade_documents", "rewrite_query", "generate", "check_grounding", "abstain", "finalize"]


def build_graph(deps: Deps | None = None, checkpointer=None):
    from langgraph.graph import END, START, StateGraph

    nodes = Nodes(deps or default_deps())
    g = StateGraph(AgentState)
    for name in NODES:
        g.add_node(name, getattr(nodes, name))

    # `retrieve` receives a small Send payload, not the whole state, so it gets its own typed adapter.
    def retrieve(payload: RetrievePayload) -> dict:
        return nodes.retrieve(payload)
    g.add_node("retrieve", retrieve)

    g.add_edge(START, "route_question")
    g.add_conditional_edges("route_question", after_route, {
        "direct_reply": "direct_reply", "contextualize": "contextualize", "decompose": "decompose",
        "prepare_clarification": "prepare_clarification", "retrieve": "retrieve"})
    g.add_edge("prepare_clarification", "ask_clarification")
    for src in ("contextualize", "decompose", "rewrite_query", "ask_clarification"):
        g.add_conditional_edges(src, send_retrievals, ["retrieve"])
    g.add_edge("retrieve", "grade_documents")   # plain edge: runs once after ALL parallel retrieves finish
    g.add_conditional_edges("grade_documents", grade_target, {"generate": "generate", "rewrite_query": "rewrite_query", "abstain": "abstain"})
    g.add_conditional_edges("generate", generate_target, {"check_grounding": "check_grounding", "finalize": "finalize"})
    g.add_conditional_edges("check_grounding", grounding_target, {"generate": "generate", "finalize": "finalize"})
    g.add_edge("direct_reply", "finalize")
    g.add_edge("abstain", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)


@lru_cache(maxsize=1)
def get_graph():
    """Compiled graph with the real LLM and retriever (cached per process)."""
    return build_graph()


def export_mermaid(graph=None) -> str:
    return (graph or get_graph()).get_graph().draw_mermaid()

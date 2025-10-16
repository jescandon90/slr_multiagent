from langgraph.graph import StateGraph, START
from typing import TypedDict

from agents.controller_agent import ControllerAgent
from agents.query_agent import QueryAgent
from agents.embed_agent import EmbedAgent
from agents.retrieval_agent import RetrievalAgent
from agents.safety_agent import SafetyAgent
from agents.audit_agent import AuditAgent
from agents.answer_agent import AnswerAgent


class GraphState(TypedDict, total=False):
    text: str
    pdf_path: str
    search_query: str
    reformulated_query: str
    embedding: list
    retrieved_docs: list
    is_safe: bool
    drift_score: float
    next: str
    answer: str


def build_graph():
    graph = StateGraph(GraphState)

    agents = {
        "ControllerAgent": ControllerAgent("Controller"),
        "QueryAgent": QueryAgent(),
        "EmbedAgent": EmbedAgent("Embed"),
        "RetrievalAgent": RetrievalAgent("Retrieval"),
        "SafetyAgent": SafetyAgent("Safety"),
        "AuditAgent": AuditAgent("Audit"),
        "AnswerAgent": AnswerAgent(
            project_name="Microfinance SLR",
            api_token="",
            org_id=""
        ),
    }

    # Add nodes
    graph.add_node("ControllerAgent", agents["ControllerAgent"].run)
    graph.add_node("QueryAgent", agents["QueryAgent"].run)
    graph.add_node("EmbedAgent", agents["EmbedAgent"].run)
    graph.add_node("RetrievalAgent", agents["RetrievalAgent"].run)
    graph.add_node("SafetyAgent", agents["SafetyAgent"].run)
    graph.add_node("AuditAgent", agents["AuditAgent"].run)
    graph.add_node("AnswerAgent", agents["AnswerAgent"].run)

    # Chain
    graph.add_edge("ControllerAgent", "QueryAgent")
    graph.add_edge("QueryAgent", "EmbedAgent")
    graph.add_edge("EmbedAgent", "RetrievalAgent")
    graph.add_edge("RetrievalAgent", "SafetyAgent")
    graph.add_edge("SafetyAgent", "AuditAgent")
    graph.add_edge("AuditAgent", "AnswerAgent")

    graph.add_edge(START, "ControllerAgent")

    return graph

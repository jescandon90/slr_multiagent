from langgraph.graph import StateGraph, START
from typing import TypedDict
from agents.query_agent import QueryAgent
from agents.retrieval_agent import RetrievalAgent
from agents.answer_agent import AnswerAgent

class QueryState(TypedDict, total=False):
    search_query: str
    reformulated_query: str
    retrieved_docs: list
    answer: str

def build_query_graph():
    graph = StateGraph(QueryState)

    agents = {
        "QueryAgent": QueryAgent("Query"),
        "RetrievalAgent": RetrievalAgent("Retrieval"),
        "AnswerAgent": AnswerAgent("Answer")
    }

    graph.add_node("QueryAgent", agents["QueryAgent"].run)
    graph.add_node("RetrievalAgent", agents["RetrievalAgent"].run)
    graph.add_node("AnswerAgent", agents["AnswerAgent"].run)

    graph.add_edge(START, "QueryAgent")
    graph.add_edge("QueryAgent", "RetrievalAgent")
    graph.add_edge("RetrievalAgent", "AnswerAgent")

    return graph

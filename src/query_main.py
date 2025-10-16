import sys, os
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from query_graph import build_query_graph

if __name__ == "__main__":
    graph = build_query_graph()
    app = graph.compile()

    context = {"search_query": "What ML models exist in microfinance credit risk?"}
    result = app.invoke(context)

    print("\n=== FINAL ANSWER ===")
    print(result.get("answer", "No answer generated."))

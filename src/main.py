import sys, os
import yaml
from graph_builder import build_graph
from utils.config_loader import load_rag_config  # o la ruta donde tengas esa función

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

config = load_rag_config()
for k, v in config.items():
    os.environ[k] = str(v)

if __name__ == "__main__":
    graph = build_graph()
    app = graph.compile()

    input_data = {
        "pdf_path": "./data/papers/microfinance.pdf"
    }

    result = app.invoke(input_data)

    print("\n=== FINAL ANSWER ===")
    print(result.get("answer", "No answer found."))

    print("\n=== PIPELINE SUMMARY ===")
    print(f"Docs retrieved: {len(result.get('retrieved_docs', []))}")
    print(f"Safe: {result.get('is_safe', 'N/A')} | Drift: {result.get('drift_score', 'N/A')}")

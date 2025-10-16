import os
from ollama_embed import ollama_generate
from utils.config_loader import load_rag_config

class QueryAgent:
    def __init__(self, name="Query"):
        self.name = name
        self.config = load_rag_config()
        self.model = self.config.get("GEN_MODEL", "llama3.2")

    def run(self, state):
        print(f"[{self.name}] Running QueryAgent with state:", state)

        query = state.get("search_query")
        if not query:
            raise ValueError("Missing 'search_query' in state")

        prompt = (
            f"You are a scientific research assistant specialized in microfinance and AI.\n"
            f"Reformulate the following question for an academic information retrieval system.\n\n"
            f"Original query:\n{query}\n\n"
            f"Return a single clear and academically worded reformulation."
        )

        reformulated = ollama_generate(prompt, model=self.model)
        print(f"\n[{self.name}] Reformulated query:", reformulated, "\n")

        state["reformulated_query"] = reformulated.strip()
        return state

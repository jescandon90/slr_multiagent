import os
from pinecone import Pinecone
from ollama_embed import embed_texts_ollama
from utils.config_loader import load_rag_config

class RetrievalAgent:
    def __init__(self, name="Retrieval"):
        self.name = name
        self.config = load_rag_config()
        self.pc = Pinecone(api_key=self.config["PINECONE_API_KEY"])
        self.index = self.pc.Index(self.config["PINECONE_INDEX"])
        self.model = self.config.get("EMBED_MODEL", "mxbai-embed-large")

    def run(self, state):
        print(f"[{self.name}] Running RetrievalAgent with state:", state)

        query = state.get("reformulated_query")
        if not query:
            raise ValueError("No 'reformulated_query' provided in state")

        print(f"[{self.name}] Generating embedding for query...")
        vector = embed_texts_ollama([query], model=self.model)[0]

        print(f"[{self.name}] Querying Pinecone index '{self.config['PINECONE_INDEX']}' ...")
        results = self.index.query(vector=vector, top_k=5, include_metadata=True)

        matches = results.get("matches", [])
        print(f"[{self.name}] Retrieved {len(matches)} documents.")
        for m in matches:
            meta = m.get("metadata", {})
            print(f"   • Doc | score={m.get('score', 0):.4f} | source={meta.get('source')}")

        state["retrieved_docs"] = matches
        return state

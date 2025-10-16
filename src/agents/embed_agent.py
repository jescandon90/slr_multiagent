import os
import uuid
from utils.config_loader import load_rag_config
from utils.pdf_loader import extract_text_from_pdf
from ollama_embed import embed_texts_ollama
from pinecone import Pinecone

def chunk_text(text, chunk_size=800, overlap=100):
    """Divide el texto en segmentos con solapamiento."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


class EmbedAgent:
    def __init__(self, name="Embed"):
        self.name = name
        self.config = load_rag_config()

        # Carga clave y nombre del índice desde config
        api_key = os.environ.get("PINECONE_API_KEY") or self.config.get("PINECONE_API_KEY")
        index_name = os.environ.get("PINECONE_INDEX") or self.config.get("PINECONE_INDEX")

        if not api_key or not index_name:
            raise ValueError("Missing Pinecone credentials or index name.")

        self.pc = Pinecone(api_key=api_key)
        self.index = self.pc.Index(index_name)

    def run(self, context):
        print(f"[{self.name}] Context received by {self.name}Agent:", context)

        pdf_path = context.get("pdf_path")
        text = context.get("text")

        if not text and not pdf_path:
            raise ValueError("No text or PDF provided for embedding")

        # Cargar texto desde PDF si aplica
        if pdf_path:
            print(f"[{self.name}] Reading PDF: {pdf_path}")
            text = extract_text_from_pdf(pdf_path)

        print(f"[{self.name}] Splitting text into chunks...")
        chunks = chunk_text(text)
        print(f"[{self.name}] Total chunks: {len(chunks)}")

        # Generar embeddings
        model_name = self.config.get("EMBED_MODEL", "mxbai-embed-large")
        print(f"[{self.name}] Generating embeddings for {len(chunks)} chunks using model: {model_name}")
        embeddings = embed_texts_ollama(chunks, model=model_name)

        # Validar forma y tamaño de cada embedding
        for i, emb in enumerate(embeddings):
            if isinstance(emb[0], list):  # Corrige embeddings anidados
                emb = emb[0]
                embeddings[i] = emb
            print(f"[DEBUG] Chunk {i+1}: embedding length = {len(emb)}")

            if len(emb) != int(self.config.get("EMBED_DIM", 1024)):
                raise ValueError(
                    f"Embedding dimension mismatch: expected {self.config.get('EMBED_DIM', 1024)}, got {len(emb)}"
                )

        # Subir a Pinecone
        print(f"[{self.name}] Uploading embeddings to Pinecone index...")
        vectors = [
            {
                "id": str(uuid.uuid4()),
                "values": emb,  # cada emb es una lista de floats
                "metadata": {
                    "source": pdf_path or "manual_text",
                    "agent": self.name,
                    "text": chunk
                },
            }
            for chunk, emb in zip(chunks, embeddings)
        ]

        self.index.upsert(vectors=vectors)
        print(f"[{self.name}] Uploaded {len(vectors)} embeddings successfully.")

        # Retornar embedding principal (promedio) al contexto
        context["embedding"] = embeddings[0]
        return context

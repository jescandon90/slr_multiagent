import os
from typing import List, Dict, Any, Iterable, Optional
from pinecone import Pinecone

def get_pc(api_key: Optional[str] = None) -> Pinecone:
    key = api_key or os.environ.get("PINECONE_API_KEY")
    if not key:
        raise RuntimeError("PINECONE_API_KEY is required")
    return Pinecone(api_key=key)

def get_index(pc: Pinecone, index_name: str):
    return pc.Index(index_name)

def upsert_vectors(index, namespace: str, ids: List[str], vectors: List[List[float]], metadata: Optional[List[Dict[str, Any]]] = None):
    if metadata is None:
        metadata = [{} for _ in ids]
    items = [{"id": i, "values": v, "metadata": m} for i, v, m in zip(ids, vectors, metadata)]
    # Pinecone SDK v3 upsert signature:
    index.upsert(vectors=items, namespace=namespace)

def query_topk(index, namespace: str, vector: List[float], top_k: int = 3, include_metadata: bool = True) -> List[Dict[str, Any]]:
    res = index.query(
        vector=vector,
        top_k=top_k,
        include_metadata=include_metadata,
        namespace=namespace
    )
    # Normalize to a list of dicts
    matches = []
    for m in res.matches:
        matches.append({
            "id": m["id"] if isinstance(m, dict) else getattr(m, "id", None),
            "score": m["score"] if isinstance(m, dict) else getattr(m, "score", None),
            "metadata": m.get("metadata") if isinstance(m, dict) else getattr(m, "metadata", None)
        })
    return matches

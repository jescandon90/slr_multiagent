import os
import requests
import json
import time
from typing import List, Iterable

def get_ollama_base() -> str:
    return os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

# === EMBEDDINGS ===
def embed_texts_ollama(texts: Iterable[str], model: str) -> List[List[float]]:
    """
    Genera embeddings usando Ollama /api/embeddings.
    """
    base = get_ollama_base()
    url = f"{base}/api/embeddings"
    vectors = []
    for t in texts:
        payload = {"model": model, "prompt": t}
        resp = requests.post(url, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        vectors.append(data["embedding"])
        time.sleep(0.01)
    return vectors

import subprocess

def ollama_generate(prompt: str, model: str = "llama3.1") -> str:
    """
    Genera texto usando el CLI de Ollama (modo seguro en macOS).
    """
    try:
        cmd = ["ollama", "run", model]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out, err = proc.communicate(prompt)
        if proc.returncode != 0:
            raise RuntimeError(f"Ollama CLI error: {err.strip()}")
        return out.strip()
    except FileNotFoundError:
        raise RuntimeError("Ollama CLI not found. Make sure it's installed and in your PATH.")


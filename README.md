# RAG Drift & Retrieval Evaluation Lab (Pinecone + Ollama)

This lab measures **semantic drift** between two embedding snapshots (baseline vs. updated)
and evaluates **retrieval stability** using Pinecone namespaces and a local Ollama embedding model.

- **Embeddings**: Ollama (`mxbai-embed-large` by default)
- **Vector DB**: Pinecone (existing index, reused safely via temporary namespaces)
- **Use case**: Compare baseline vs updated corpora, compute drift metrics, and measure retrieval agreement.

## Why namespaces?
We write the **same IDs** into two namespaces:
- `<prefix>-baseline`
- `<prefix>-updated`

This avoids touching any production vectors while letting you query both snapshots side‑by‑side.

---

## Quick Start

1) **Prereqs**
- Python 3.10+
- `ollama` running locally and serving embeddings
- Pinecone API key and an existing index

2) **Install**

```bash
pip install -r requirements.txt
```

3) **Config**
- Copy `.env.example` to `.env` (or export env vars).
- Edit `config/rag_config.yaml` with your Pinecone index and infra defaults.

4) **Run**

```bash
python src/drift_lab.py   --prefix driftlab   --k 3   --queries data/queries.json
```

If `queries.json` is not provided, the script auto-generates queries from the corpus.

5) **Outputs**
- `outputs/drift_report.json` – key metrics (avg drift, top‑1 agreement, precision@k)
- `outputs/drift_pairs.csv` – per‑ID drift values
- `outputs/retrieval_agreement.csv` – per‑query agreement and candidates

---

## What gets measured?

### 1) Semantic Drift
For each document ID present in both snapshots:
- `drift_i = 1 - cosine(emb_baseline_i, emb_updated_i)`
- **Average drift** and distribution are reported.

### 2) Retrieval Stability
For each query:
- Query both namespaces separately
- Compare **Top‑1 ID** (`agreement@1`)
- Compute **precision@k** against the expected doc (if available) or by ID matching across snapshots

---

## Safety / Hygiene
- Uses **temporary namespaces** (`<prefix>-baseline` and `<prefix>-updated`) so your production data stays untouched.
- You can delete the namespaces afterwards from Pinecone if desired.

---

## Notes
- The lab will try to **load** corpora from `data/baseline_corpus.json` and `data/updated_corpus.json`.
- If they don't exist, it **auto‑generates** a small microfinance‑themed corpus and minor edited variants to simulate drift.

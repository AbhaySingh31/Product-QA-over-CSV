# Product Q&A Demo — Local SLMs (CSV-only, Ollama)

A fast, **offline-friendly** Retrieval-Augmented Generation (RAG) demo that answers questions over your **local CSV documents** (product reviews & offerings).  
**No cloud APIs required** — uses **Ollama** with your **local SLMs**:

- **Embeddings:** `gte-large` (configurable)
- **Answering:** `llama3.2` *or* `gemma3:4b-instruct` (configurable)
- **Reasoning (optional):** `deepseek-r1` for query rewriting & support-check
- (Optional) **Coder:** `qwen2.5-coder` for code-like transforms (not needed for day-1)

> You can switch models in the UI or via `.env` without changing code.

---

## Architecture (what happens)

1) **Ingest (offline build step)**  
   - Load CSVs from `/data` (e.g., `reviews.csv`, `offerings.csv`).  
   - Normalize to unified schema: `id, product, kind, text, url, ts, source`.  
   - Chunk text (≈400–800 chars).  
   - **Embed with Ollama** (`/api/embeddings`, model=`EMBED_MODEL`, default `gte-large`).  
   - Save **FAISS index** + `meta.json` for citations.

2) **Retrieve (online query)**  
   - **Hybrid search**: vector (FAISS) + keyword (BM25).  
   - (Optional) **Rerank** top results by a quick reasoning pass using `deepseek-r1` to prefer directly supportive snippets.

3) **Answer (online)**  
   - **Draft answer** with `CHAT_MODEL` (default `llama3.2`).  
   - **Cite snippets** as `[Source k]`.  
   - **Support-check** (optional): `deepseek-r1` verifies claims are supported; otherwise the app abstains and shows sources.

---

## Why local SLMs?
- **Privacy & speed:** your CSVs never leave your machine.
- **Robustness:** hybrid retrieval (BM25 + vectors) beats vectors-only on short, structured text.
- **Trust:** citations + support-check minimize hallucinations.

---

## Requirements

- Preinstalled: **Python, Ollama** (running at `http://localhost:11434`), Tesseract OCR (not used by default).  
- Python packages (install via `requirements.txt`):  
  `streamlit, pandas, numpy, faiss-cpu, rank-bm25, python-dotenv, requests`

> Internet access is not required for the app (Ollama serves local models).

---

## Setup

1) **Install deps**
```bash
pip install -r requirements.txt
```

2) **Ensure models are present in Ollama** (names you can use)
- Embeddings: `gte-large`
- Chat (pick one): `llama3.2`, `llama3.3`, `gemma3:4b-instruct`
- Reasoning (optional): `deepseek-r1`
- Coder (optional): `qwen2.5-coder`

> If a model isn’t present, use `ollama run <model>` once to pull it (when allowed).
> In a fully offline hackathon, organizers typically pre-pull these for you.

3) **(Optional) Configure `.env`**
```
# Ollama
OLLAMA_HOST=http://localhost:11434

# Models (override via UI if you like)
EMBED_MODEL=gte-large
CHAT_MODEL=llama3.2
REASON_MODEL=deepseek-r1
```

4) **Add/replace your CSVs** in `./data/`
   - `reviews.csv` and `offerings.csv` are included as examples.  
   - Edit or replace with your real files (keep headers similar or adjust `normalize()` in `ingest.py`).

5) **Build the index**
```bash
python ingest.py
```
You should see: `Indexed <N> chunks from <M> items.`

6) **Run the app**
```bash
streamlit run app.py
```
Open the local URL Streamlit prints.

---

## How to demo (script)

1) Ask: “What do customers dislike about *Widget A* battery life?”  
   - Show citations expanding the exact review snippets.
2) Ask: “Compare Widget A vs B — top pros & cons.”  
   - Mention hybrid retrieval; point to citations.
3) Toggle **Support Check** on, ask a tough/rare question.  
   - If not supported, it abstains and shows sources — trust by design.

---

## Files

```
product-qa-demo-local-slm/
├─ app.py                # Streamlit UI + retrieval + local SLM answering
├─ ingest.py             # CSV ingestion, chunking, embeddings via Ollama
├─ retriever.py          # Hybrid retrieval (FAISS + BM25)
├─ ollama_client.py      # Tiny Ollama REST wrapper (embeddings & chat)
├─ requirements.txt
├─ .env                  # optional; configure Ollama host & model names
├─ data/
│  ├─ reviews.csv        # sample dataset (you can replace)
│  ├─ offerings.csv      # sample dataset (you can replace)
│  └─ index/             # generated (faiss.index, vectors.npy, meta.json)
└─ README.md
```

---

## Extending later
- Add **filters** (product/date/category).  
- Add **OCR** (Tesseract) for scans, then index OCR text with `source=ocr`.  
- Add **reranker** pass with `deepseek-r1` judge on top-20 → top-8.  
- Add **feedback** buttons to collect thumbs-up/down for evals.

---

## Troubleshooting
- **Index not found** → run `python ingest.py`.  
- **Bad retrieval** → check chunk sizes (400–800 chars), and confirm the `text` field is mapped correctly.  
- **Ollama errors** → ensure daemon is running and models exist (`ollama ps`, `ollama list`).  
- **Latency** → reduce top-k; disable support-check; prefer `llama3.2` over larger models.

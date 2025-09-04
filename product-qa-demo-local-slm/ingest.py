# ingest.py — CSV-only ingestion & indexing via Ollama embeddings
import os, re, json, numpy as np, pandas as pd
from pathlib import Path
import faiss
from dotenv import load_dotenv
from ollama_client import embed_texts

load_dotenv()

DATA_DIR = Path("data")
INDEX_DIR = DATA_DIR / "index"
INDEX_DIR.mkdir(parents=True, exist_ok=True)

EMBED_MODEL = os.getenv("EMBED_MODEL", "gte-large")

def load_csvs():
    rows = []
    for fname in ["reviews.csv", "offerings.csv"]:
        p = DATA_DIR / fname
        if p.exists():
            df = pd.read_csv(p)
            rows.append(df)
    if rows:
        return pd.concat(rows, ignore_index=True)
    return pd.DataFrame()

def normalize(df):
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    id_col = next((c for c in df.columns if c in ["id", "review_id", "offering_id"]), None)
    prod_col = next((c for c in df.columns if c in ["product", "product_name", "sku"]), None)
    txt_col = next((c for c in df.columns if c in ["review", "review_text", "description", "details", "text"]), None)
    url_col = next((c for c in df.columns if c in ["url", "link"]), None)
    ts_col  = next((c for c in df.columns if c in ["timestamp", "created_at", "date"]), None)

    rows = []
    for i, r in df.iterrows():
        rows.append({
            "id": r.get(id_col, i),
            "product": r.get(prod_col, "unknown"),
            "kind": "csv",
            "text": str(r.get(txt_col, ""))[:5000],
            "url": r.get(url_col, None),
            "ts": r.get(ts_col, None),
            "source": "csv"
        })
    return pd.DataFrame(rows)

def chunk_text(text, max_len=700):
    sents = re.split(r"(?<=[.!?])\s+", text)
    chunks, cur = [], ""
    for s in sents:
        if len(cur) + len(s) <= max_len:
            cur += (" " if cur else "") + s
        else:
            if cur: chunks.append(cur)
            cur = s
    if cur: chunks.append(cur)
    return chunks if chunks else [text[:max_len]]

def build_corpus(df: pd.DataFrame):
    docs = []
    for _, r in df.iterrows():
        t = str(r["text"]).strip()
        if not t: continue
        for ch in chunk_text(t):
            docs.append({
                "doc_id": r["id"],
                "product": r["product"],
                "text": ch,
                "url": r["url"],
                "ts": r["ts"],
                "source": r["source"],
            })
    return pd.DataFrame(docs)

def embed_and_index(corpus_df):
    texts = corpus_df["text"].tolist()
    vecs = embed_texts(EMBED_MODEL, texts)
    X = np.array(vecs, dtype="float32")
    # Normalize for cosine
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    Xn = X / norms

    np.save(INDEX_DIR / "vectors.npy", Xn)
    dim = Xn.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(Xn)
    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
    corpus_df.to_json(INDEX_DIR / "meta.json", orient="records")

if __name__ == "__main__":
    raw = load_csvs()
    if raw.empty:
        print("No CSVs found. Put files in data/ (e.g., reviews.csv, offerings.csv).")
        raise SystemExit(1)
    unified = normalize(raw)
    corpus = build_corpus(unified)
    if corpus.empty:
        print("No text found. Check your CSV mapping in normalize().")
        raise SystemExit(1)
    embed_and_index(corpus)
    print(f"Indexed {len(corpus)} chunks from {len(unified)} items.")

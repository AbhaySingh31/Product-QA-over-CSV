# retriever.py — Hybrid retrieval (FAISS + BM25)
import json, numpy as np
from pathlib import Path
import faiss
from rank_bm25 import BM25Okapi

INDEX_DIR = Path("data/index")

class HybridRetriever:
    def __init__(self, use_bm25=True):
        self.meta = json.loads((INDEX_DIR / "meta.json").read_text())
        self.texts = [m["text"] for m in self.meta]
        self.vecs = np.load(INDEX_DIR / "vectors.npy")
        self.index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
        self.use_bm25 = use_bm25
        if use_bm25:
            tokenized = [t.lower().split() for t in self.texts]
            self.bm25 = BM25Okapi(tokenized)

    def search(self, query, top_k=8, alpha=0.6):
        # Vector search
        import numpy as np
        from ollama_client import embed_texts
        import os
        qvec = np.array(embed_texts(os.getenv("EMBED_MODEL", "gte-large"), [query])[0], dtype="float32")
        qvec = qvec / (np.linalg.norm(qvec) + 1e-9)
        D, I = self.index.search(qvec[None, :], top_k)
        vec_scores = D[0]

        if self.use_bm25:
            bm_scores = np.array(self.bm25.get_scores(query.lower().split()))
            bm_idx = bm_scores.argsort()[-top_k:][::-1]
            cand_idx = np.unique(np.concatenate([I[0], bm_idx]))
            scores = []
            for idx in cand_idx:
                v = float(vec_scores[list(I[0]).index(idx)]) if idx in I[0] else 0.0
                b = float(bm_scores[idx])
                scores.append((idx, alpha * v + (1 - alpha) * (b / (b + 1e-6))))
            ranked = sorted(scores, key=lambda x: x[1], reverse=True)[:top_k]
            return [self.meta[i] for i, _ in ranked]

        return [self.meta[i] for i in I[0]]

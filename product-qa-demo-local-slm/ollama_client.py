# ollama_client.py
import os, requests, json
from typing import List

OLLAMA = os.getenv("OLLAMA_HOST", "http://localhost:11434")

class OllamaError(RuntimeError):
    pass

def embed_texts(model: str, texts: List[str]):
    url = f"{OLLAMA}/api/embeddings"
    out = []
    for t in texts:
        resp = requests.post(url, json={"model": model, "prompt": t}, timeout=120)
        if resp.status_code != 200:
            raise OllamaError(f"Embeddings HTTP {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        if "embedding" not in data:
            raise OllamaError(f"No embedding in response: {data}")
        out.append(data["embedding"])
    return out

def chat(model: str, system: str, user: str) -> str:
    url = f"{OLLAMA}/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "options": {"temperature": 0.2}
    }
    resp = requests.post(url, json=payload, timeout=180)
    if resp.status_code != 200:
        raise OllamaError(f"Chat HTTP {resp.status_code}: {resp.text[:200]}")
    data = resp.json()
    try:
        return data["message"]["content"]
    except Exception:
        return json.dumps(data)[:500]

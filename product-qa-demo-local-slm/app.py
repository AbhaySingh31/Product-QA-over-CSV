# app.py (Streamlit UI using local SLMs via Ollama)
import os
import streamlit as st
from retriever import HybridRetriever
from dotenv import load_dotenv
from ollama_client import chat

load_dotenv()

st.set_page_config(page_title="Product Q&A (Local SLMs)", layout="wide")
st.title("Product Reviews & Offerings Q&A — Local SLMs")
st.caption("CSV-only • Hybrid Retrieval • Citations • Optional support-check")

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Results to retrieve", 3, 20, 8)
    alpha = st.slider("Hybrid weight (vector ↔ keyword)", 0.0, 1.0, 0.6)
    chat_model = st.text_input("CHAT_MODEL", os.getenv("CHAT_MODEL", "llama3.2"))
    support_check = st.toggle("Support-check with reasoning model", value=False)
    reason_model = st.text_input("REASON_MODEL", os.getenv("REASON_MODEL", "deepseek-r1"))

# Load retriever
try:
    retriever = HybridRetriever(use_bm25=True)
except Exception as e:
    st.error("Index not found. Run: `python ingest.py`.")
    st.stop()

q = st.text_input("Ask about products, reviews, or offerings:", 
                  placeholder="What do customers dislike about battery life on Widget A?", value="")

def support_verdict(question: str, answer: str, snippets: list, model: str) -> str:
    numbered = "\n\n".join([f"[Source {i+1}] {h['text']}" for i, h in enumerate(snippets)])
    sys = (
        "You verify answers against provided sources. "
        "Return PASS if every claim is supported by at least one source; else FAIL and list unsupported claims."
    )
    user = f"Question: {question}\n\nAnswer: {answer}\n\nSources:\n{numbered}"
    try:
        return chat(model, sys, user)
    except Exception as e:
        return "SKIPPED (reasoning model unavailable)"

if st.button("Search") or q:
    with st.spinner("Retrieving relevant passages..."):
        hits = retriever.search(q or " ", top_k=top_k, alpha=alpha)

    st.subheader("Citations")
    for i, h in enumerate(hits, 1):
        meta = f"{h.get('source','')} • {h.get('product','')} • {h.get('ts','')}"
        link = f"[{h.get('url','')}]({h.get('url','')})" if h.get('url') else ""
        with st.expander(f"{i}. {meta} {link}"):
            st.write(h.get("text", ""))

    # Compose answer using CHAT_MODEL
    try:
        context = "\n\n".join([f"[Source {i+1}] {h['text']}" for i, h in enumerate(hits)])[:12000]
        sys = (
            "You are a careful analyst. Answer ONLY using the provided sources. "
            "Cite as [Source N] where N matches the snippet numbers. If unsure, say you don't know."
        )
        user = f"Question: {q}\n\nSources:\n{context}\n\nAnswer:"
        ans = chat(chat_model, sys, user)
        st.subheader("Answer (draft)")
        st.write(ans)

        if support_check:
            st.subheader("Support Check")
            verdict = support_verdict(q, ans, hits, reason_model)
            st.code(verdict)
    except Exception as e:
        st.info("Chat model not available — showing sources above.")

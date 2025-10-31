import os
import io
from typing import List, Tuple
from dataclasses import dataclass

import streamlit as st
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import requests

load_dotenv()

st.set_page_config(page_title="PDF Question Answering (RAG)", page_icon="📄", layout="wide")
st.title("📄 PDF Question Answering (RAG)")

with st.sidebar:
    st.markdown("### ⚙️ Settings")
    default_model = os.getenv("OPENROUTER_MODEL", os.getenv("OPENAI_MODEL", "meta-llama/llama-3.1-8b-instruct"))
    model_name = st.text_input(
        "Model (OpenRouter id)",
        value=default_model,
        help="e.g. meta-llama/llama-3.1-8b-instruct"
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    top_k = st.slider("Context chunks (k)", 1, 8, 4, 1)
    chunk_size = st.slider("Chunk size (words)", 200, 1200, 750, 50)
    chunk_overlap = st.slider("Chunk overlap (words)", 0, 400, 150, 25)
    st.markdown("---")

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", os.getenv("OPENAI_API_KEY", ""))
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
APP_NAME = os.getenv("APP_NAME", "PDF RAG Demo")
APP_URL = os.getenv("APP_URL", "http://localhost:8501")

@st.cache_resource(show_spinner=False)
def get_embedder():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def chunk_text(text: str, chunk_size: int = 750, chunk_overlap: int = 150) -> List[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_size - chunk_overlap)
    i = 0
    while i < len(words):
        chunk = words[i:i + chunk_size]
        chunks.append(" ".join(chunk))
        i += step
    return chunks

def load_pdf_to_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = [p.extract_text() or "" for p in reader.pages]
    return "\n\n".join(pages)

@dataclass
class VectorIndex:
    index: faiss.IndexFlatIP
    embeddings: np.ndarray
    chunks: List[str]

def build_index(chunks: List[str]) -> VectorIndex:
    model = get_embedder()
    embs = model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
    dim = embs.shape[1]
    faiss_index = faiss.IndexFlatIP(dim)
    faiss_index.add(embs.astype(np.float32))
    return VectorIndex(index=faiss_index, embeddings=embs, chunks=chunks)

def search(index: VectorIndex, query: str, k: int = 4) -> List[Tuple[str, float]]:
    model = get_embedder()
    q = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    scores, ids = index.index.search(q, k)
    results = []
    for i, s in zip(ids[0], scores[0]):
        if i == -1:
            continue
        results.append((index.chunks[i], float(s)))
    return results

def call_openrouter(model: str, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
    if not OPENROUTER_API_KEY:
        return "⚠️ No OPENROUTER_API_KEY set. Showing retrieved context only."
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": APP_URL,
        "X-Title": APP_NAME,
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": float(temperature),
    }
    try:
        r = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=60)
        r.raise_for_status()
        data = r.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"⚠️ OpenRouter request failed: {e}"

st.subheader("1) Upload a PDF")
pdf_file = st.file_uploader("Choose a PDF file", type=["pdf"])
build_clicked = st.button("Build index")

if "vindex" not in st.session_state:
    st.session_state.vindex = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []

if build_clicked and pdf_file is not None:
    with st.spinner("Reading and chunking PDF..."):
        text = load_pdf_to_text(pdf_file.read())
        chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if len(chunks) == 0:
            st.error("Couldn't extract text from this PDF.")
        else:
            vindex = build_index(chunks)
            st.session_state.vindex = vindex
            st.session_state.chunks = chunks
            st.success(f"Indexed {len(chunks)} chunks.")

st.subheader("2) Ask a question")
query = st.text_input("Your question", placeholder="Ask something about your PDF…")
ask = st.button("Answer")

if ask:
    if st.session_state.vindex is None:
        st.warning("Please upload a PDF and build the index first.")
    elif not query.strip():
        st.warning("Type a question.")
    else:
        with st.spinner("Searching relevant chunks..."):
            results = search(st.session_state.vindex, query, k=top_k)
        if not results:
            st.info("No relevant chunks found.")
        else:
            with st.expander("🔎 Retrieved context"):
                for i, (ch, sc) in enumerate(results, 1):
                    st.markdown(f"**Chunk {i} — score {sc:.3f}**")
                    st.write(ch)

            context = "\n\n---\n\n".join([r[0] for r in results])
            system = (
                "You are a concise assistant. Answer using ONLY the provided context. "
                "If the answer is not in the context, say you don't know."
            )
            user = f"Context:\n{context}\n\nQuestion: {query}"

            answer = call_openrouter(model_name, system, user, temperature)
            st.markdown("### ✅ Answer")
            st.write(answer)

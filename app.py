import os
import json
import numpy as np
import streamlit as st
import google.generativeai as genai


def l2_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / max(n, eps)


def load_index(index_dir: str):
    X = np.load(os.path.join(index_dir, "embeddings.npy"))
    with open(os.path.join(index_dir, "records.json"), "r", encoding="utf-8") as f:
        records = json.load(f)
    return X, records


def configure_genai(api_key: str):
    genai.configure(api_key=api_key)


def embed_query(text: str, model: str = "text-embedding-004"):
    resp = genai.embed_content(model=model, content=text, task_type="retrieval_query")
    return resp.get("embedding") if isinstance(resp, dict) else getattr(resp, "embedding", None)


def search_cosine(X: np.ndarray, records, query_vec, top_k: int = 5):
    q = l2_normalize(np.asarray(query_vec, dtype=np.float32))
    scores = X @ q
    idx = np.argsort(-scores)[:top_k]
    return [(float(scores[i]), records[i]) for i in idx]


def generate_answer(query: str, contexts, model: str = "gemini-2.0-flash") -> str:
    ctx_strings = []
    for i, r in enumerate(contexts, start=1):
        snippet = (r.get("data_text") or "").strip()
        url = r.get("data_url") or ""
        src = r.get("source_title") or ""
        ctx_strings.append(f"[Doc {i}] source: {src} | url: {url}\n{snippet}")
    prompt = (
        "You are a helpful assistant. Use ONLY the provided documents to answer the question. "
        "Cite specific docs (Doc 1, Doc 2, ...) when relevant. If the answer isn't in the docs, say so.\n\n"
        + "\n\n".join(ctx_strings)
        + f"\n\nQuestion: {query}\nAnswer:"
    )
    model_obj = genai.GenerativeModel(model)
    resp = model_obj.generate_content(prompt)
    return getattr(resp, "text", "")


st.set_page_config(page_title="Telegram RAG", layout="wide")
st.title("Telegram RAG — Local Retrieval")

api_key = st.text_input("Google AI Studio API Key", type="password", value=os.getenv("GOOGLE_AI_STUDIO_API_KEY", ""))
index_dir = st.text_input("Index directory", value="index")

col1, col2 = st.columns(2)
with col1:
    query = st.text_area("Query", value="What happened in Aden protests?")
with col2:
    top_k = st.slider("Top-k docs", min_value=1, max_value=50, value=5)

run_retrieval = st.button("Retrieve")
run_answer = st.button("Generate Answer")

if run_retrieval or run_answer:
    if not api_key:
        st.error("Please provide GOOGLE_AI_STUDIO_API_KEY")
    else:
        try:
            configure_genai(api_key)
            X, records = load_index(index_dir)
            q_emb = embed_query(query)
            hits = search_cosine(X, records, q_emb, top_k=top_k)
            st.subheader("Top results")
            for rank, (score, r) in enumerate(hits, start=1):
                with st.expander(f"{rank}) score={score:.4f} | source={r.get('source_title')} | url={r.get('data_url')}"):
                    st.write((r.get("data_text") or "").strip())
            if run_answer:
                ctx = [r for _, r in hits]
                st.subheader("Answer")
                ans = generate_answer(query, ctx)
                st.write(ans)
        except Exception as e:
            st.error(f"Error: {e}")

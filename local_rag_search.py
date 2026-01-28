import os
import json
import argparse
import logging
from typing import List, Dict, Any, Tuple
import numpy as np
from tqdm import tqdm
from dotenv import load_dotenv
from sklearn.neighbors import NearestNeighbors
import google.generativeai as genai
try:
    # New Google GenAI SDK (preferred for text-embedding-001)
    from google import genai as genai2
except Exception:
    genai2 = None  # type: ignore


def empty_to_none(obj: Any) -> Any:
    """Recursively convert empty strings to None and drop empty list items."""
    if isinstance(obj, str):
        s = obj.strip()
        return None if s == "" else obj
    if isinstance(obj, list):
        cleaned = [empty_to_none(x) for x in obj]
        cleaned = [x for x in cleaned if x is not None]
        return cleaned if cleaned else None
    if isinstance(obj, dict):
        return {k: empty_to_none(v) for k, v in obj.items()}
    return obj


def load_json_array(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    raise ValueError("Expected a JSON array at top-level.")


def compose_doc_text(r: Dict[str, Any]) -> str:
    parts = []
    for key in [
        "data_text",
        "source_title",
        "source_region_title",
    ]:
        v = r.get(key)
        if isinstance(v, str) and v.strip():
            parts.append(v.strip())
    # add topics/keywords/hashtags as tags
    for list_key in ["data_topics", "data_keywords", "hashtags"]:
        vals = r.get(list_key)
        if isinstance(vals, list):
            parts.append(" ".join(str(x) for x in vals if x))
    return "\n".join(parts) if parts else (r.get("data_text") or "")


def l2_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / max(n, eps)


def build_index(records: List[Dict[str, Any]], embeddings: List[List[float]]) -> Tuple[np.ndarray, List[Dict[str, Any]], NearestNeighbors]:
    vecs = [np.asarray(e, dtype=np.float32) for e in embeddings]
    X = np.vstack([l2_normalize(v) for v in vecs])
    nn = NearestNeighbors(n_neighbors=10, metric="cosine")
    nn.fit(X)
    return X, records, nn


def search_cosine(X: np.ndarray, records: List[Dict[str, Any]], query_vec: List[float], top_k: int = 5):
    q = l2_normalize(np.asarray(query_vec, dtype=np.float32))
    scores = X @ q
    idx = np.argsort(-scores)[:top_k]
    return [(float(scores[i]), records[i]) for i in idx]


def fmt_time(ms: Any) -> str:
    try:
        return str(ms)
    except Exception:
        return "NA"


def save_index(out_dir: str, X: np.ndarray, records: List[Dict[str, Any]]):
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "embeddings.npy"), X)
    with open(os.path.join(out_dir, "records.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)
    logging.info("Saved index to %s (embeddings: %s, records: %d)", out_dir, X.shape, len(records))


def load_index(index_dir: str) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    X = np.load(os.path.join(index_dir, "embeddings.npy"))
    with open(os.path.join(index_dir, "records.json"), "r", encoding="utf-8") as f:
        records = json.load(f)
    logging.info("Loaded index from %s (embeddings: %s, records: %d)", index_dir, X.shape, len(records))
    return X, records


_GENAI2_CLIENT = None


def configure_genai():
    load_dotenv()
    api_key = os.getenv("GOOGLE_AI_STUDIO_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_AI_STUDIO_API_KEY not set in environment/.env")
    # Configure legacy SDK for generation calls
    genai.configure(api_key=api_key)
    # Configure new SDK for embeddings if available
    global _GENAI2_CLIENT
    if genai2 is not None:
        _GENAI2_CLIENT = genai2.Client(api_key=api_key)


def _extract_embedding(obj: Any) -> List[float] | None:
    # Handle google-genai shapes
    try:
        if hasattr(obj, "embeddings"):
            emb = obj.embeddings
            if isinstance(emb, list) and emb:
                item = emb[0]
                if hasattr(item, "values"):
                    return list(item.values)
                if isinstance(item, list):
                    return list(item)
        if hasattr(obj, "embedding"):
            emb = getattr(obj, "embedding")
            if hasattr(emb, "values"):
                return list(emb.values)
            if isinstance(emb, list):
                return list(emb)
    except Exception:
        pass
    # Handle dicts from google-generativeai
    if isinstance(obj, dict):
        emb = obj.get("embedding")
        if isinstance(emb, dict) and "values" in emb:
            return list(emb["values"])  # type: ignore[index]
        if isinstance(emb, list):
            return list(emb)
    return None


def embed_texts(texts: List[str], model: str = "gemini-embedding-001") -> List[List[float]]:
    embs: List[List[float]] = []
    dim_guess = None
    for t in tqdm(texts, desc="Embedding docs"):
        try:
            vec = None
            if _GENAI2_CLIENT is not None:
                resp = _GENAI2_CLIENT.models.embed_content(model=model, contents=t)
                vec = _extract_embedding(resp)
            else:
                resp = genai.embed_content(model=model, content=t, task_type="retrieval_document")
                vec = _extract_embedding(resp)
            if dim_guess is None and isinstance(vec, list):
                dim_guess = len(vec)
            if vec is None:
                raise RuntimeError("No embedding returned")
            embs.append(vec)
        except Exception as e:
            logging.error("Embedding failed: %s", e)
            # fallback to zeros with guessed dim or 768
            embs.append([0.0] * (dim_guess or 768))
    logging.info("Embedded %d documents (model=%s, dim=%s)", len(texts), model, dim_guess or 'unknown')
    return embs


def embed_query(text: str, model: str = "gemini-embedding-001") -> List[float]:
    logging.info("Embedding query with model=%s", model)
    if _GENAI2_CLIENT is not None:
        resp = _GENAI2_CLIENT.models.embed_content(model=model, contents=text)
        vec = _extract_embedding(resp)
        if vec is None:
            raise RuntimeError("No embedding returned")
        return vec
    resp = genai.embed_content(model=model, content=text, task_type="retrieval_query")
    vec = _extract_embedding(resp)
    if vec is None:
        raise RuntimeError("No embedding returned")
    return vec


def generate_answer(query: str, contexts: List[Dict[str, Any]], model: str = "gemini-2.0-flash") -> str:
    # Build a grounded prompt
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
    logging.info("Generating answer with model=%s and %d context docs", model, len(contexts))
    model_obj = genai.GenerativeModel(model)
    resp = model_obj.generate_content(prompt)
    text = getattr(resp, "text", "")
    return text


def cmd_build(args: argparse.Namespace):
    logging.info("Command: build | input=%s | out_dir=%s", args.input, args.out_dir)
    configure_genai()
    # load and clean data
    raw = load_json_array(args.input)
    clean = [empty_to_none(r) for r in raw]
    # docs + texts
    records = []
    texts = []
    for r in clean:
        rec = {
            "data_id": r.get("data_id"),
            "data_url": r.get("data_url"),
            "data_text": r.get("data_text"),
            "source_title": r.get("source_title"),
            "source_region_title": r.get("source_region_title"),
            "data_topics": r.get("data_topics"),
            "data_keywords": r.get("data_keywords"),
            "hashtags": r.get("hashtags"),
            "timestamp": r.get("timestamp"),
        }
        records.append(rec)
        texts.append(compose_doc_text(rec))
    # embed docs
    logging.info("Starting document embedding for %d records", len(records))
    doc_embs = embed_texts(texts)
    X, records, _ = build_index(records, doc_embs)
    save_index(args.out_dir, X, records)
    logging.info("Built index at %s", args.out_dir)
    print(f"Built index: {args.out_dir} | docs: {len(records)} | dim: {X.shape[1]}")


def cmd_query(args: argparse.Namespace):
    logging.info("Command: query | index_dir=%s | k=%d | q=%s", args.index_dir, args.k, args.q)
    configure_genai()
    X, records = load_index(args.index_dir)
    q_emb = embed_query(args.q)
    hits = search_cosine(X, records, q_emb, top_k=args.k)
    print(f"\nTop {args.k} results:\n")
    for rank, (score, r) in enumerate(hits, start=1):
        text = (r.get("data_text") or "").replace("\n", " ").strip()
        if len(text) > 260:
            text = text[:260] + "…"
        print(f"{rank}) score={score:.4f} | source={r.get('source_title')} | time={fmt_time(r.get('timestamp'))}")
        print(f"   url: {r.get('data_url')}")
        print(f"   text: {text}\n")


def cmd_ask(args: argparse.Namespace):
    logging.info("Command: ask | index_dir=%s | k=%d | q=%s", args.index_dir, args.k, args.q)
    configure_genai()
    X, records = load_index(args.index_dir)
    q_emb = embed_query(args.q)
    hits = search_cosine(X, records, q_emb, top_k=args.k)
    ctx = [r for _, r in hits]
    answer = generate_answer(args.q, ctx)
    print("\nAnswer:\n")
    print(answer)
    print("\nContext used:")
    for i, r in enumerate(ctx, start=1):
        print(f"Doc {i}: {r.get('data_url')} | {r.get('source_title')}")


def setup_logging(log_file: str, level: int = logging.INFO):
    logger = logging.getLogger()
    logger.setLevel(level)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    # Console
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(formatter)
    # File
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(formatter)
    # Avoid duplicate handlers
    logger.handlers = []
    logger.addHandler(ch)
    logger.addHandler(fh)
    logging.info("Logging initialized (file=%s)", log_file)


def main():
    ap = argparse.ArgumentParser(description="Local RAG search with Google AI Studio embeddings")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_build = sub.add_parser("build", help="Embed JSON data and build local index")
    p_build.add_argument("--input", default="har.json", help="Path to JSON array file (har.json)")
    p_build.add_argument("--out-dir", default="index", help="Directory to save index")
    p_build.add_argument("--log-file", default="rag.log", help="Path to log file")
    p_build.set_defaults(func=cmd_build)

    p_query = sub.add_parser("query", help="Embed a query and retrieve relevant docs")
    p_query.add_argument("--index-dir", default="index", help="Index directory")
    p_query.add_argument("--q", required=True, help="Query text")
    p_query.add_argument("--k", type=int, default=5, help="Top-k results")
    p_query.add_argument("--log-file", default="rag.log", help="Path to log file")
    p_query.set_defaults(func=cmd_query)

    p_ask = sub.add_parser("ask", help="Retrieve and generate an answer with Gemini")
    p_ask.add_argument("--index-dir", default="index", help="Index directory")
    p_ask.add_argument("--q", required=True, help="Question text")
    p_ask.add_argument("--k", type=int, default=5, help="Top-k context docs")
    p_ask.add_argument("--log-file", default="rag.log", help="Path to log file")
    p_ask.set_defaults(func=cmd_ask)

    args = ap.parse_args()
    setup_logging(args.log_file)
    args.func(args)


if __name__ == "__main__":
    main()

import argparse
import os
from dotenv import load_dotenv
import google.generativeai as genai
from qdrant_utils import get_qdrant_client, search as q_search


def configure_genai():
    load_dotenv()
    api_key = os.getenv("GOOGLE_AI_STUDIO_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_AI_STUDIO_API_KEY not set in environment/.env")
    genai.configure(api_key=api_key)


def embed_query(text: str, model: str = "text-embedding-004"):
    resp = genai.embed_content(model=model, content=text, task_type="retrieval_query")
    return resp.get("embedding") if isinstance(resp, dict) else getattr(resp, "embedding", None)


def generate_answer(query: str, contexts, model: str = "gemini-2.0-flash") -> str:
    ctx_strings = []
    for i, r in enumerate(contexts, start=1):
        snippet = (r.get("data_text") or "").strip()
        url = r.get("data_url") or ""
        src = r.get("source_title") or ""
        ctx_strings.append(f"[Doc {i}] source: {src} | url: {url}\n{snippet}")
    prompt = (
        "Use ONLY the provided documents to answer. Cite Doc numbers. If not in docs, say so.\n\n"
        + "\n\n".join(ctx_strings)
        + f"\n\nQuestion: {query}\nAnswer:"
    )
    model_obj = genai.GenerativeModel(model)
    resp = model_obj.generate_content(prompt)
    return getattr(resp, "text", "")


def main():
    ap = argparse.ArgumentParser(description="Query Qdrant and optionally ask via Gemini")
    ap.add_argument("--collection", default="telegram_posts", help="Qdrant collection name")
    ap.add_argument("--q", required=True, help="Query text")
    ap.add_argument("--k", type=int, default=5, help="Top-k results")
    ap.add_argument("--ask", action="store_true", help="Generate an answer with Gemini")
    args = ap.parse_args()

    configure_genai()
    client = get_qdrant_client()
    q_emb = embed_query(args.q)
    hits = q_search(client, args.collection, q_emb, top_k=args.k)

    print(f"\nTop {args.k} results from Qdrant:\n")
    for rank, (score, r) in enumerate(hits, start=1):
        text = (r.get("data_text") or "").replace("\n", " ").strip()
        if len(text) > 260:
            text = text[:260] + "…"
        print(f"{rank}) score={score:.4f} | source={r.get('source_title')} | url={r.get('data_url')}")
        print(f"   text: {text}\n")

    if args.ask:
        ctx = [r for _, r in hits]
        ans = generate_answer(args.q, ctx)
        print("\nAnswer:\n")
        print(ans)
        print("\nContext used:")
        for i, r in enumerate(ctx, start=1):
            print(f"Doc {i}: {r.get('data_url')} | {r.get('source_title')}")


if __name__ == "__main__":
    main()

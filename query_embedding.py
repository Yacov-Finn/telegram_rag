# pip install google-genai
import os
from google import genai

# set env var: export GOOGLE_API_KEY="..."  (or on Windows: setx GOOGLE_API_KEY "...")
client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

def embed_query(text: str, model: str = "gemini-embedding-001") -> list[float]:
    # If you *must* match your existing corpus embeddings, try model="text-embedding-004"
    # but it may be deprecated now (Jan 2026). See note above.
    res = client.models.embed_content(
        model=model,
        contents=text,
    )
    # res.embeddings is the vector(s)
    # depending on SDK version it can be list-like; below works for common cases:
    return res.embeddings[0].values if hasattr(res.embeddings[0], "values") else res.embeddings[0]

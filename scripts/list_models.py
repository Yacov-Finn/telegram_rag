import os
from google import genai

api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise SystemExit("GOOGLE_API_KEY not set")

client = genai.Client(api_key=api_key)
models = list(client.models.list())
print("Total models:", len(models))
for m in models:
    try:
        print(m.name)
    except Exception:
        pass

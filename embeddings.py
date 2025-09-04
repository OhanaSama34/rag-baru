import os, requests
from dotenv import load_dotenv
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/embedding-001:embedContent"

def gemini_embed(texts: list[str]) -> list[list[float]]:
    #koreksi pake x-goog-api-key bukan Bearer
    headers = {"x-goog-api-key": API_KEY, "Content-Type": "application/json"}
    vectors = []
    for t in texts:
        body = {"model": "models/embedding-001", "content": {"parts":[{"text": t}]}}
        r = requests.post(EMBED_URL, headers=headers, json=body)
        r.raise_for_status()
        data = r.json()
        vectors.append(data["embedding"]["values"])  # Fix: 'values' bukan 'value'
    return vectors
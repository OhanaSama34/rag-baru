import os, requests
from dotenv import load_dotenv
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/embedding-001:embedContent"

def gemini_embed(texts: list[str]) -> list[list[float]]:
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    vectors = []
    for t in texts:  # bisa di-batch
        body = {"model": "models/embedding-001", "content": {"parts":[{"text": t}]}}
        r = requests.post(EMBED_URL, headers=headers, json=body)
        r.raise_for_status()
        data = r.json()
        vectors.append(data["embedding"]["value"])  # cek field sesuai response
    return vectors

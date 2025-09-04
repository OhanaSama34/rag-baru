import os, requests
from dotenv import load_dotenv
from embeddings import gemini_embed
from chromadb import PersistentClient

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
GENERATE_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent"

def retrieve(query: str, k=3):
    client = PersistentClient(path="chroma_db")
    col = client.get_collection("docs")
    #koreksi embeddingnya ke gemini_embed aja
    query_embedding = gemini_embed([query])[0]
    results = col.query(query_embeddings=[query_embedding], n_results=k)
    return results["documents"][0], results["metadatas"][0]

def build_prompt(question, contexts):
    context_text = "\n\n---\n\n".join(contexts)
    return f"""
Konteks berikut diambil dari dokumen:
{context_text}

Pertanyaan: {question}

Jawab berdasarkan konteks di atas. Jika tidak ada informasi, katakan tidak tahu.
"""

def gemini_generate(prompt):
    # koreksi: pake x-goog-api-key bukan Bearer
    headers = {"x-goog-api-key": API_KEY, "Content-Type": "application/json"}
    body = {"contents":[{"parts":[{"text": prompt}]}]}
    r = requests.post(GENERATE_URL, headers=headers, json=body)
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]

if __name__ == "__main__":
    q = "Siapa itu muhammad al fatih?"
    docs, metas = retrieve(q)
    prompt = build_prompt(q, docs)
    ans = gemini_generate(prompt)
    print("Answer:", ans)

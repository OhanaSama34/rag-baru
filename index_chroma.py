import os
from chromadb import PersistentClient
from embeddings import gemini_embed
from ingest import load_pdf, chunk_text

def build_index(pdf_path: str):
    # 1) load data
    text = load_pdf(pdf_path)

    #koreksi: tambahin argumen pdf_path
    docs = chunk_text(text, pdf_path)

    # 2) embeddings
    texts = [d.page_content for d in docs]

    #koreksi: pake gemini_embed dari modul embeddings
    vecs = gemini_embed(texts)

    # 3) chroma persist
    client = PersistentClient(path="chroma_db")
    if "docs" in [c.name for c in client.list_collections()]:
        client.delete_collection("docs")
    col = client.create_collection("docs")

    col.add(
        ids=[f"doc-{i}" for i in range(len(texts))],
        documents=texts,
        metadatas=[d.metadata for d in docs],
        embeddings=vecs
    )
    print("Indexed:", len(texts))

if __name__ == "__main__":
    build_index("data/sample.pdf")

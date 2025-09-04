from PyPDF2 import PdfReader
from langchain.text_splitter import CharacterTextSplitter
from langchain.schema import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import chromadb


# --- Load PDF ---
def load_pdf(path: str):
    reader = PdfReader(path)
    text = "".join(page.extract_text() or "" for page in reader.pages)
    return text


# --- Chunking ---
#koreksi: tambahin nilai default di parameter path biar ga error kalo lupa
def chunk_text(text: str, path: str = "unknown", chunk_size=1000, overlap=200):
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=chunk_size,
        chunk_overlap=overlap
    )
    chunks = splitter.split_text(text)
    return [Document(page_content=c, metadata={"source": path}) for c in chunks]

# ini hapus aja gapapa
# if __name__ == "__main__":
#     # File PDF kamu
#     path = "data/sample.pdf"

#     # 1. Baca PDF
#     text = load_pdf(path)

#     # 2. Potong jadi chunks
#     docs = chunk_text(text, path)
#     print(f"✅ Total chunks: {len(docs)}")

#     # 3. Inisialisasi Chroma + Embeddings
#     client = chromadb.PersistentClient(path="./chroma_db")
#     embedding_fn = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

#     # 4. Buat collection (jika belum ada)
#     try:
#         col = client.create_collection("docs")
#         print("✅ Collection 'docs' berhasil dibuat")
#     except:
#         col = client.get_collection("docs")
#         print("⚠️ Collection 'docs' sudah ada, menambahkan data baru")

#     # 5. Tambahkan data ke Chroma
#     for i, doc in enumerate(docs):
#         emb = embedding_fn.embed_query(doc.page_content)  # pakai embed_query untuk 1 teks
#         col.add(
#             documents=[doc.page_content],
#             embeddings=[emb],
#             metadatas=[doc.metadata],
#             ids=[str(i)]
#         )

#     print("🎉 Data berhasil dimasukkan ke Chroma!")

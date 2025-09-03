from fastapi import FastAPI
from pydantic import BaseModel
from rag_query import retrieve, build_prompt, gemini_generate

app = FastAPI()

class QueryRequest(BaseModel):
    question: str
    top_k: int = 3

@app.post("/query")
def query(req: QueryRequest):
    docs, metas = retrieve(req.question, req.top_k)
    prompt = build_prompt(req.question, docs)
    ans = gemini_generate(prompt)
    return {"answer": ans, "sources": metas}

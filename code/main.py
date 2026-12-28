from fastapi import FastAPI
from pydantic import BaseModel
from retriever import search, chat

app = FastAPI()

class SearchRequest(BaseModel):
    query: str
    top_k : int = 5
    
class ChatSchema(BaseModel):
    query : str
    top_k : int = 5

@app.get("/health")
def health_check():
    return {"status": "ok"}
    
@app.post("/search")
def search_papers(req: SearchRequest):
    results = search(query = req.query, top_k = req.top_k)
    return {"query": req.query, "results": results}
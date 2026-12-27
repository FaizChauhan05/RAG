import chromadb
from rank_bm25 import BM250kapi
from sentence_transformers import SentenceTransformer

DB_PATH = "/Users/faiz/Desktop/Projects/RAGit/chroma_db"
COLLECTION_NAME = "research_papers"

model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="mps")
client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_collection(name=COLLECTION_NAME)

#Building bm25 keyword index
all_data = collection.get(include = ["documents", "metadatas"])
ALL_IDS = all_data["ids"]
ALL_DOCS = all_data["documents"]
ALL_METADATA = all_data["metadatas"]

tokenized_docs = [doc.lower().split() for doc in ALL_DOCS]
bm25 = BM250kapi(tokenized_docs)

#Search functions

def vector_search(query : str, top_k : int = 15, filename : str | None = None) -> list[dict]:
    query_vec = model.encode([query], normalize_embeddings = True).tolist()
    
    where_filter = {"filename" : filename} if filename else None
    
    results = collection.query(
        query_embeddings = query_vec, 
        n_results = top_k,
        where = where_filter,
    )
    
    hits = []
    for doc_id, doc, meta in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
    ):
        hits.append({"id" : doc_id, "text" : doc, "metadata" : meta})
    return hits
    

def bm25_search(query : str, top_k : int = 15, filename : str | None = None) -> list[dict]:
    scores = bm25.get_scores(query.lower().split())
    
    candidates = [
        (scores [i], i)
        for i in range(len(scores)
        if not filename or ALL_METADATA[i].get("filename") == filename
        
    ]
    candidates.sort(key = lambda x: x[0], reverse = True)
    
    return [
        {"id": ALL_IDS[i], "text": ALL_DOCS[i], "metadata": ALL_METADATA[i]}
        for _, i in candidates[:top_k]
    ]


if __name__ == "__main__":
    hits = search("how much CPU RAM did FAISS require before and after compression?", top_k=5)
    for i, hit in enumerate(hits, start = 1):
        print(f"\n--- #{i} | {hit['metadata']['filename']} (Page {hit['metadata']['page']}) ---")
        print(hit["text"][:300])
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

DB_PATH = "/Users/faiz/Desktop/Projects/RAGit/chroma_db"
COLLECTION_NAME = "research_papers"

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="mps")
model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="mps")
client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_collection(name=COLLECTION_NAME)

#Building bm25 keyword index
all_data = collection.get(include = ["documents", "metadatas"])
ALL_IDS = all_data["ids"]
ALL_DOCS = all_data["documents"]
ALL_METADATA = all_data["metadatas"]

tokenized_docs = [doc.lower().split() for doc in ALL_DOCS]
bm25 = BM25Okapi(tokenized_docs)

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
        for i in range(len(scores))
        if not filename or ALL_METADATA[i].get("filename") == filename
        
    ]
    candidates.sort(key = lambda x: x[0], reverse = True)
    
    return [
        {"id": ALL_IDS[i], "text": ALL_DOCS[i], "metadata": ALL_METADATA[i]}
        for _, i in candidates[:top_k]
    ]
    
def search(
    query : str, 
    top_k : int = 5,
    filename : str | None = None,
    ) -> list[dict]:
    
    vector_hits = vector_search(query, top_k=top_k, filename=filename)
    bm25_hits = bm25_search(query, top_k = top_k, filename = filename)
    
    scores = {}
    items = {}
    
    for rank, hit in enumerate(vector_hits, start = 1):
        doc_id = hit["id"]
        items[doc_id] = hit
        scores[doc_id] = scores.get(doc_id, 0) + 1/(60 + rank)
        
    for rank, hit in enumerate(bm25_hits, start = 1):
        doc_id = hit["id"]
        items[doc_id] = hit
        scores[doc_id] = scores.get(doc_id, 0) + 1 / (60+rank)
        
    best_ids = sorted(scores, key = scores.get, reverse = True)[:15]
    candidates = [items[doc_id] for doc_id in best_ids]
    
    if not candidates:
        return []
        
    pairs = []
    for hit in candidates:
        pairs.append([query, hit["text"]])
        
    rerank_scores = reranker.predict(pairs)
    
    results = []
    for score, hit in zip(rerank_scores, candidates):
        hit["rerank_score"] = round(float(score), 4)
        results.append(hit)
    
    results.sort(key = lambda x: x["rerank_score"], reverse = True)
    return results[:top_k]


if __name__ == "__main__":
    hits = search("how much CPU RAM did FAISS require before and after compression?", top_k=5)
    for i, hit in enumerate(hits, start = 1):
        print(f"\n--- #{i} | {hit['metadata']['filename']} (Page {hit['metadata']['page']}) ---")
        print(hit["text"][:300])
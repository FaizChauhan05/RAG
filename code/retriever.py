import chromadb
from sentence_transformers import SentenceTransformer

DB_PATH = "/Users/faiz/Desktop/Projects/RAGit/chroma_db"
COLLECTION_NAME = "research_papers"

model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="mps")
client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_collection(name=COLLECTION_NAME)


def search(query : str, top_k : int = 5) -> list[dict]:
    query_vec = model.encode([query], normalize_embeddings = True).tolist()
    results = collection.query(query_embeddings = query_vec, n_results = top_k)
    
    hits = []
    for doc_id, doc, meta in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
    ):
        hits.append({"id" : doc_id, "text" : doc, "metadata" : meta})
    return hits
    
    
if __name__ == "__main__":
    hits = search("how much CPU RAM did FAISS require before and after compression?", top_k=5)
    for i, hit in enumerate(hits, start = 1):
        print(f"\n--- #{i} | {hit['metadata']['filename']} (Page {hit['metadata']['page']}) ---")
        print(hit["text"][:300])
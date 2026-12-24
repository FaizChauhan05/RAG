from sentence_transformers import SentenceTransformer
import chromadb

model = SentenceTransformer("BAAI/bge-small-en-v1.5", device = "mps")

query = "In the original RAG paper (Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks), when compressing the CPU-based FAISS Wikipedia document index to reduce memory overhead, how much CPU RAM did it require before and after compression, and how many total individual numerical values (and vectors) made up the non-parametric memory index?"


query_embedding = model.encode_query([query], normalize_embeddings=True).tolist()

client = chromadb.PersistentClient(path = "/Users/faiz/Desktop/Projects/RAGit/chroma_db")
collection = client.get_collection(name = "research_papers")

que = collection.query(
    query_embeddings = query_embedding,
    n_results = 15,
)

print(f"Query results give top 3(k) results: {que}")
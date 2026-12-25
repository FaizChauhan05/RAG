from ingestion import parse_pdfs
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb



def build_vector_db():
    pages = parse_pdfs()
    print(f"Found {len(pages)} pages")  # quick sanity check

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    texts = []
    metadatas = []
    ids = []

    for doc in pages:
        chunks = splitter.split_text(doc["text"])
        for i, chunk in enumerate(chunks):
            texts.append(chunk)
            metadatas.append({
                "filename": doc["filename"],
                "page": doc["page"],
                "title": doc["metadata"].get("title") or doc["filename"],
            })
            ids.append(f"{doc['filename']}_p{doc['page']}_c{i}")

    print(f"Created {len(texts)} chunks")

    # Outside the loops — runs once for all chunks
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    vectors = model.encode(texts, normalize_embeddings=True).tolist()

    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(name="research_papers")

    collection.add(
        ids=ids,
        embeddings=vectors,
        documents=texts,
        metadatas=metadatas,
    )

    print(f"Stored {collection.count()} vectors in ./chroma_db")

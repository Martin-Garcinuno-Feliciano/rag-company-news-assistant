from pathlib import Path
from typing import Any

import chromadb
import pandas as pd

from src.embeddings import embed_query, embed_texts


CHUNKS_PATH = Path("data/processed/chunks.csv")
CHROMA_DIR = Path("vector_store/chroma")
COLLECTION_NAME = "company_news_chunks"


def get_chroma_client() -> chromadb.PersistentClient:
    """Create a persistent ChromaDB client."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_or_create_collection():
    """Get or create the Chroma collection."""
    client = get_chroma_client()
    return client.get_or_create_collection(name=COLLECTION_NAME)


def reset_collection() -> None:
    """Delete and recreate the Chroma collection."""
    client = get_chroma_client()

    existing_collections = [collection.name for collection in client.list_collections()]

    if COLLECTION_NAME in existing_collections:
        client.delete_collection(name=COLLECTION_NAME)

    client.get_or_create_collection(name=COLLECTION_NAME)


def build_vector_store(chunks_path: Path = CHUNKS_PATH) -> dict[str, int]:
    """Embed chunks and store them in ChromaDB."""
    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {chunks_path}. Run python src/chunking.py first."
        )

    chunks_df = pd.read_csv(chunks_path)

    required_columns = [
        "chunk_id",
        "chunk_text",
        "title",
        "source",
        "url",
        "date",
        "company",
        "file_name",
    ]

    missing_columns = [
        column for column in required_columns if column not in chunks_df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns in chunks file: {missing_columns}")

    reset_collection()
    collection = get_or_create_collection()

    documents = chunks_df["chunk_text"].tolist()
    embeddings = embed_texts(documents)

    ids = chunks_df["chunk_id"].tolist()

    metadatas = (
        chunks_df[
            [
                "title",
                "source",
                "url",
                "date",
                "company",
                "file_name",
                "chunk_index",
            ]
        ]
        .astype(str)
        .to_dict(orient="records")
    )

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return {
        "chunks_added": len(ids),
        "collection_count": collection.count(),
    }


def search_similar_chunks(question: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Search the vector store for chunks most similar to the question."""
    collection = get_or_create_collection()

    if collection.count() == 0:
        raise ValueError("Vector store is empty. Run ingestion/build first.")

    query_embedding = embed_query(question)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    retrieved_chunks = []

    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for chunk_id, document, metadata, distance in zip(
        ids,
        documents,
        metadatas,
        distances,
    ):
        retrieved_chunks.append(
            {
                "chunk_id": chunk_id,
                "chunk_text": document,
                "metadata": metadata,
                "distance": float(distance),
            }
        )

    return retrieved_chunks


def main() -> None:
    result = build_vector_store()

    print("Vector store build complete.")
    print(f"Chunks added: {result['chunks_added']}")
    print(f"Collection count: {result['collection_count']}")

    test_question = "What companies are investing in AI infrastructure?"
    retrieved = search_similar_chunks(test_question, top_k=3)

    print(f"\nTest question: {test_question}")
    print("\nTop retrieved chunks:")
    for item in retrieved:
        metadata = item["metadata"]
        print(
            f"- {metadata['company']} | {metadata['title']} | "
            f"distance={item['distance']:.4f}"
        )


if __name__ == "__main__":
    main()
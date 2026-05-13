from pathlib import Path
from typing import Any

import pandas as pd


ARTICLES_PATH = Path("data/processed/articles.csv")
CHUNKS_PATH = Path("data/processed/chunks.csv")


def split_text_into_chunks(
    text: str,
    chunk_size: int = 120,
    chunk_overlap: int = 30,
) -> list[str]:
    """
    Split text into overlapping word-based chunks.

    chunk_size: number of words per chunk
    chunk_overlap: number of words repeated between chunks
    """
    words = text.split()

    if not words:
        return []

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))

        if end >= len(words):
            break

        start = end - chunk_overlap

    return chunks


def create_chunks_from_articles(
    articles_df: pd.DataFrame,
    chunk_size: int = 120,
    chunk_overlap: int = 30,
) -> list[dict[str, Any]]:
    """Create chunk records while preserving article metadata."""
    chunk_records = []

    for article_index, row in articles_df.iterrows():
        article_chunks = split_text_into_chunks(
            text=row["text"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for chunk_index, chunk_text in enumerate(article_chunks):
            chunk_id = f"{row['file_name'].replace('.txt', '')}_chunk_{chunk_index:03d}"

            chunk_records.append(
                {
                    "chunk_id": chunk_id,
                    "article_index": int(article_index),
                    "chunk_index": int(chunk_index),
                    "file_name": row["file_name"],
                    "title": row["title"],
                    "source": row["source"],
                    "url": row["url"],
                    "date": row["date"],
                    "company": row["company"],
                    "chunk_text": chunk_text,
                }
            )

    return chunk_records


def main() -> None:
    if not ARTICLES_PATH.exists():
        raise FileNotFoundError(
            f"Processed articles file not found: {ARTICLES_PATH}. "
            "Run python src/ingest.py first."
        )

    articles_df = pd.read_csv(ARTICLES_PATH)

    chunks = create_chunks_from_articles(articles_df)

    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    chunks_df = pd.DataFrame(chunks)
    chunks_df.to_csv(CHUNKS_PATH, index=False)

    print("Chunking complete.")
    print(f"Articles loaded: {len(articles_df)}")
    print(f"Chunks created: {len(chunks_df)}")
    print(f"Chunks saved to: {CHUNKS_PATH}")

    print("\nExample chunk:")
    example = chunks_df.iloc[0]
    print(f"Chunk ID: {example['chunk_id']}")
    print(f"Title: {example['title']}")
    print(f"Text: {example['chunk_text'][:300]}...")


if __name__ == "__main__":
    main()
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.chunking import create_chunks_from_articles
from src.ingest import load_articles, save_articles_to_csv
from src.rag_pipeline import answer_question
from src.vector_store import build_vector_store


app = FastAPI(
    title="Company News RAG Assistant",
    description=(
        "Retrieval-augmented generation API for answering questions "
        "about company news articles using semantic search and source-grounded responses."
    ),
    version="1.0.0",
)


class AskRequest(BaseModel):
    question: str = Field(
        min_length=5,
        description="User question about the ingested company news articles.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Number of relevant chunks to retrieve.",
    )


class AskResponse(BaseModel):
    question: str
    answer: str
    generation_mode: str
    sources: list[dict[str, Any]]


@app.get("/health")
def health_check() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "Company News RAG Assistant",
    }


@app.post("/ingest")
def ingest_documents() -> dict[str, Any]:
    """
    Load raw article files, parse metadata, chunk the text,
    and rebuild the Chroma vector store.
    """
    articles = load_articles()
    save_articles_to_csv(articles)

    import pandas as pd

    articles_df = pd.DataFrame(articles)
    chunks = create_chunks_from_articles(articles_df)

    chunks_df = pd.DataFrame(chunks)
    chunks_path = "data/processed/chunks.csv"
    chunks_df.to_csv(chunks_path, index=False)

    vector_result = build_vector_store()

    return {
        "status": "ingested",
        "articles_loaded": len(articles),
        "chunks_created": len(chunks),
        "vector_store": vector_result,
    }


@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest) -> dict[str, Any]:
    result = answer_question(
        question=request.question,
        top_k=request.top_k,
    )

    return result
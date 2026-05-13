# Company News RAG Assistant

## Project Overview

This project builds a retrieval-augmented generation system for answering questions about company news articles.

The system ingests article files, extracts metadata, chunks the text, creates embeddings, stores them in a ChromaDB vector database, retrieves relevant chunks for a user question, and returns a source-grounded answer through a FastAPI API.

The project is designed as an AI engineering portfolio project focused on:

- Document ingestion
- Text chunking
- Embeddings
- Vector search
- Retrieval-augmented generation
- Source-grounded responses
- FastAPI deployment
- Docker containerization

## What Is RAG?

RAG stands for Retrieval-Augmented Generation.

A RAG system combines two steps:

1. **Retrieval**: search a document collection and retrieve the most relevant text chunks.
2. **Generation**: generate an answer using the retrieved chunks as source context.

Instead of answering only from a model's internal knowledge, the system answers using the documents provided to it.

In this project, the system can work in two modes:

- **OpenAI mode**: uses an OpenAI model to generate a natural-language answer from retrieved sources.
- **Fallback mode**: generates a source-grounded answer directly from retrieved chunks without using an external LLM.

Fallback mode makes the project runnable without requiring an API key or paid API quota.

## Tech Stack

- Python
- FastAPI
- Pydantic
- Uvicorn
- pandas
- sentence-transformers
- ChromaDB
- OpenAI API, optional
- python-dotenv
- Docker

## Dataset / Source Material

The project uses manually prepared company news article summaries stored as `.txt` files.

The current article set focuses on AI infrastructure news related to:

- OpenAI
- NVIDIA
- Microsoft
- Google

The raw article files are stored in:

```text
data/raw/articles/
```

Each article follows this format:

```text
title: Article title
source: Source name
url: Source URL
date: YYYY-MM-DD
company: Company name

Article summary or notes go here.
```

The project intentionally uses manually prepared article summaries instead of full scraped articles. This keeps the repository lightweight, avoids scraping instability, and focuses the project on the RAG pipeline.

## Project Structure

```text
rag-company-news-assistant/
│
├── data/
│   ├── raw/
│   │   └── articles/
│   └── processed/
│
├── vector_store/
│
├── src/
│   ├── __init__.py
│   ├── api.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── ingest.py
│   ├── rag_pipeline.py
│   └── vector_store.py
│
├── examples/
│   └── sample_questions.json
│
├── reports/
│   └── evaluation_notes.md
│
├── tests/
│
├── Dockerfile
├── .dockerignore
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Architecture

The system follows this pipeline:

```text
Raw article files
    ↓
Ingestion
    ↓
Structured articles CSV
    ↓
Chunking
    ↓
Text chunks CSV
    ↓
Embedding generation
    ↓
ChromaDB vector store
    ↓
User question
    ↓
Semantic retrieval
    ↓
Answer generation
    ↓
Answer + sources
```

## Workflow

### 1. Article Ingestion

Run:

```bash
python src/ingest.py
```

This script:

- Reads `.txt` article files from `data/raw/articles/`
- Parses metadata such as title, source, URL, date, and company
- Extracts the article body
- Saves structured article data to CSV

Output:

```text
data/processed/articles.csv
```

Example output:

```text
Article ingestion complete.
Articles loaded: 8
Processed file saved to: data/processed/articles.csv
```

### 2. Text Chunking

Run:

```bash
python src/chunking.py
```

This script:

- Loads the processed articles
- Splits article text into overlapping word-based chunks
- Preserves metadata for each chunk
- Saves chunks to CSV

Output:

```text
data/processed/chunks.csv
```

Example output:

```text
Chunking complete.
Articles loaded: 8
Chunks created: 15
Chunks saved to: data/processed/chunks.csv
```

### 3. Build the Vector Store

Run:

```bash
python -m src.vector_store
```

This script:

- Loads the text chunks
- Creates embeddings using `sentence-transformers`
- Stores chunk embeddings in ChromaDB
- Runs a test semantic search query

Output:

```text
vector_store/chroma/
```

Example output:

```text
Vector store build complete.
Chunks added: 15
Collection count: 15
```

### 4. Run the RAG Pipeline

Run:

```bash
python -m src.rag_pipeline
```

This script:

- Takes a sample question
- Retrieves relevant chunks from ChromaDB
- Generates an answer using OpenAI mode or fallback mode
- Returns the answer and source metadata

Example question:

```text
What are the main AI infrastructure themes across the articles?
```

Example generation mode:

```text
fallback
```

Fallback mode means the system generated the answer directly from retrieved chunks without using an external LLM.

## Environment Variables

Create a local `.env` file in the project root.

For fallback mode:

```env
USE_OPENAI=false
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-4.1-mini
```

For OpenAI mode:

```env
USE_OPENAI=true
OPENAI_API_KEY=sk-your-real-api-key
OPENAI_MODEL=gpt-4.1-mini
```

The `.env` file is ignored by Git and should not be uploaded to GitHub.

The repository includes `.env.example` as a safe template.

## API Usage

Run the FastAPI app locally:

```bash
uvicorn src.api:app --reload
```

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

The API exposes three endpoints:

```text
GET  /health
POST /ingest
POST /ask
```

## API Endpoints

### Health Check

Endpoint:

```http
GET /health
```

Example response:

```json
{
  "status": "ok",
  "service": "Company News RAG Assistant"
}
```

### Ingest Documents

Endpoint:

```http
POST /ingest
```

This endpoint:

- Loads raw article files
- Parses metadata
- Chunks article text
- Builds the ChromaDB vector store

Example response:

```json
{
  "status": "ingested",
  "articles_loaded": 8,
  "chunks_created": 15,
  "vector_store": {
    "chunks_added": 15,
    "collection_count": 15
  }
}
```

### Ask a Question

Endpoint:

```http
POST /ask
```

Example request:

```json
{
  "question": "What are the main AI infrastructure themes across the articles?",
  "top_k": 5
}
```

Example response:

```json
{
  "question": "What are the main AI infrastructure themes across the articles?",
  "answer": "The retrieved sources suggest that the question is mainly covered by articles involving Microsoft and OpenAI. The main themes include large-scale AI datacenters, compute capacity, cloud infrastructure, specialized hardware, and the link between AI capabilities and infrastructure buildout.",
  "generation_mode": "fallback",
  "sources": [
    {
      "chunk_id": "article_05_microsoft_fairwater_datacenter_chunk_001",
      "title": "Inside the World’s Most Powerful AI Datacenter",
      "source": "Microsoft",
      "company": "Microsoft",
      "date": "2025-09-18",
      "url": "https://blogs.microsoft.com/blog/2025/09/18/inside-the-worlds-most-powerful-ai-datacenter/",
      "distance": 0.7021
    }
  ]
}
```

## Docker Usage

Build the Docker image:

```bash
docker build -t rag-news-assistant .
```

Run the container in fallback mode:

```bash
docker run -p 8000:8000 -e USE_OPENAI=false rag-news-assistant
```

Open:

```text
http://127.0.0.1:8000/docs
```

Important: after starting the Docker container, run:

```text
POST /ingest
```

before asking questions with:

```text
POST /ask
```

The vector store is generated inside the container at runtime.

## OpenAI Mode vs Fallback Mode

### OpenAI Mode

When `USE_OPENAI=true`, the system sends retrieved chunks to an OpenAI model and asks it to generate a concise answer using only the provided source context.

This produces more fluent answers but requires:

- A valid OpenAI API key
- Available API quota or billing
- Internet access

### Fallback Mode

When `USE_OPENAI=false`, the system does not call an external LLM.

Instead, it:

- Retrieves the most relevant chunks
- Summarizes retrieved evidence directly
- Returns source metadata
- Indicates that fallback mode was used

Fallback mode is useful because it makes the repository runnable without paid API access while still demonstrating the RAG retrieval pipeline.

## Example Questions

Example questions are stored in:

```text
examples/sample_questions.json
```

Example questions:

```json
[
  {
    "question": "What are the main AI-related themes across the articles?",
    "top_k": 5
  },
  {
    "question": "Which companies are mentioned in relation to AI infrastructure?",
    "top_k": 5
  },
  {
    "question": "What risks or challenges are mentioned in the articles?",
    "top_k": 5
  }
]
```

## What This Project Demonstrates

This project demonstrates core AI engineering skills:

- Building a document ingestion pipeline
- Parsing and preserving document metadata
- Chunking text for retrieval
- Generating semantic embeddings
- Using a vector database
- Performing semantic search
- Building a RAG pipeline
- Returning source-grounded answers
- Designing FastAPI endpoints
- Containerizing an AI application with Docker
- Managing environment variables safely

## Limitations

The current version has several limitations:

- The article set is small and manually prepared.
- Fallback mode is extractive and less fluent than a true LLM-generated answer.
- The system does not yet include automated evaluation of retrieval quality.
- The system does not yet include web scraping.
- The system does not yet include a frontend UI.
- The vector store is rebuilt manually through `/ingest`.

## Future Improvements

Potential extensions:

- Add more article sources
- Add automatic web scraping from selected URLs
- Add retrieval evaluation metrics
- Add reranking
- Add Streamlit frontend
- Add Ollama local LLM support
- Add OpenAI generation when API quota is available
- Add tests for ingestion, chunking, and API responses
- Add GitHub Actions for CI
- Deploy the API to a cloud platform


import os
from collections import Counter
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from openai import AuthenticationError, RateLimitError, APIConnectionError, APIError

from src.vector_store import search_similar_chunks


load_dotenv()

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
USE_OPENAI = os.getenv("USE_OPENAI", "true").lower() == "true"


def format_sources(retrieved_chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Format retrieved chunk metadata into clean source records."""
    sources = []
    seen = set()

    for item in retrieved_chunks:
        metadata = item["metadata"]

        source_key = (
            metadata.get("title"),
            metadata.get("url"),
            metadata.get("chunk_index"),
        )

        if source_key in seen:
            continue

        seen.add(source_key)

        sources.append(
            {
                "chunk_id": item["chunk_id"],
                "title": metadata.get("title"),
                "source": metadata.get("source"),
                "company": metadata.get("company"),
                "date": metadata.get("date"),
                "url": metadata.get("url"),
                "distance": round(item["distance"], 4),
            }
        )

    return sources


def build_context(retrieved_chunks: list[dict[str, Any]]) -> str:
    """Build a source-labeled context block for the LLM."""
    context_blocks = []

    for index, item in enumerate(retrieved_chunks, start=1):
        metadata = item["metadata"]

        block = f"""
[Source {index}]
Title: {metadata.get("title")}
Company: {metadata.get("company")}
Source: {metadata.get("source")}
Date: {metadata.get("date")}
URL: {metadata.get("url")}
Chunk ID: {item["chunk_id"]}

Text:
{item["chunk_text"]}
""".strip()

        context_blocks.append(block)

    return "\n\n---\n\n".join(context_blocks)


def build_prompt(question: str, context: str) -> str:
    """Create the final RAG prompt."""
    return f"""
You are a company news intelligence assistant.

Answer the user's question using only the provided source context.

Rules:
- Do not use outside knowledge.
- If the source context is insufficient, say that the provided articles do not contain enough information.
- Be concise but specific.
- Mention the companies involved when relevant.
- At the end, include a short "Sources used" section listing the source numbers.

Source context:
{context}

User question:
{question}
""".strip()


def extract_keywords(question: str) -> list[str]:
    """Extract simple keywords from the user question for fallback scoring."""
    stopwords = {
        "what",
        "which",
        "who",
        "where",
        "when",
        "why",
        "how",
        "are",
        "is",
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "across",
        "about",
        "main",
        "themes",
    }

    words = [
        word.strip(".,!?;:()[]{}\"'").lower()
        for word in question.split()
    ]

    return [word for word in words if word and word not in stopwords]


def generate_fallback_answer(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
) -> str:
    """
    Generate a simple source-grounded answer without calling an LLM.

    This is not a generative model. It summarizes retrieved sources using
    metadata and selected retrieved text. It keeps the project runnable even
    without an OpenAI API quota.
    """
    if not retrieved_chunks:
        return (
            "The vector store did not return any relevant chunks, so there is "
            "not enough information to answer the question."
        )

    companies = [
        item["metadata"].get("company", "Unknown")
        for item in retrieved_chunks
    ]

    company_counts = Counter(companies)
    company_summary = ", ".join(
        f"{company} ({count} chunk{'s' if count != 1 else ''})"
        for company, count in company_counts.items()
    )

    keywords = extract_keywords(question)

    bullet_points = []

    for index, item in enumerate(retrieved_chunks, start=1):
        metadata = item["metadata"]
        chunk_text = item["chunk_text"]

        # Keep the fallback readable by using the first 1–2 sentences.
        sentences = [
            sentence.strip()
            for sentence in chunk_text.replace("\n", " ").split(".")
            if sentence.strip()
        ]

        selected_text = ". ".join(sentences[:2])
        if selected_text:
            selected_text = selected_text + "."

        bullet_points.append(
            f"- Source {index} ({metadata.get('company')} — "
            f"{metadata.get('title')}): {selected_text}"
        )

    keyword_note = ""
    if keywords:
        keyword_note = (
            f"\n\nThe retrieval was guided by question terms such as: "
            f"{', '.join(keywords)}."
        )

    answer = f"""
The retrieved sources suggest that the question is mainly covered by articles involving: {company_summary}.

Key retrieved evidence:
{chr(10).join(bullet_points)}

This fallback answer is based directly on the retrieved chunks and does not use an external LLM.{keyword_note}

Sources used:
{", ".join(f"Source {i}" for i in range(1, len(retrieved_chunks) + 1))}
""".strip()

    return answer


def generate_openai_answer(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
) -> str:
    """Generate an answer using OpenAI based on retrieved chunks."""
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. Create a .env file with your API key."
        )

    client = OpenAI(api_key=api_key)

    context = build_context(retrieved_chunks)
    prompt = build_prompt(question=question, context=context)

    response = client.responses.create(
        model=DEFAULT_MODEL,
        input=prompt,
    )

    return response.output_text


def generate_answer(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
) -> tuple[str, str]:
    """
    Generate an answer using OpenAI if available.

    If OpenAI is unavailable due to missing key, invalid key, quota limits,
    or connection errors, fall back to a retrieval-based answer.
    """
    if not USE_OPENAI:
        return generate_fallback_answer(question, retrieved_chunks), "fallback"

    try:
        answer = generate_openai_answer(
            question=question,
            retrieved_chunks=retrieved_chunks,
        )
        return answer, "openai"

    except (
        EnvironmentError,
        AuthenticationError,
        RateLimitError,
        APIConnectionError,
        APIError,
    ) as error:
        fallback_answer = generate_fallback_answer(
            question=question,
            retrieved_chunks=retrieved_chunks,
        )

        fallback_answer = (
            f"{fallback_answer}\n\n"
            f"Note: OpenAI generation was unavailable, so fallback mode was used. "
            f"Reason: {type(error).__name__}."
        )

        return fallback_answer, "fallback"


def answer_question(question: str, top_k: int = 5) -> dict[str, Any]:
    """Retrieve relevant chunks and generate a grounded answer."""
    retrieved_chunks = search_similar_chunks(question=question, top_k=top_k)

    answer, generation_mode = generate_answer(
        question=question,
        retrieved_chunks=retrieved_chunks,
    )

    sources = format_sources(retrieved_chunks)

    return {
        "question": question,
        "answer": answer,
        "generation_mode": generation_mode,
        "sources": sources,
    }


def main() -> None:
    test_question = "What are the main AI infrastructure themes across the articles?"

    result = answer_question(
        question=test_question,
        top_k=5,
    )

    print("Question:")
    print(result["question"])

    print("\nGeneration mode:")
    print(result["generation_mode"])

    print("\nAnswer:")
    print(result["answer"])

    print("\nSources:")
    for source in result["sources"]:
        print(
            f"- {source['company']} | {source['title']} | "
            f"{source['source']} | distance={source['distance']}"
        )


if __name__ == "__main__":
    main()
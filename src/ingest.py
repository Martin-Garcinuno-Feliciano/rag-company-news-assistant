from pathlib import Path
from typing import Any

import pandas as pd


ARTICLES_DIR = Path("data/raw/articles")
PROCESSED_PATH = Path("data/processed/articles.csv")

REQUIRED_METADATA_FIELDS = ["title", "source", "url", "date", "company"]


def parse_article_file(file_path: Path) -> dict[str, Any]:
    """Parse one article text file with metadata header and article body."""
    content = file_path.read_text(encoding="utf-8").strip()

    if not content:
        raise ValueError(f"Article file is empty: {file_path}")

    lines = content.splitlines()

    metadata = {}
    body_start_index = None

    for index, line in enumerate(lines):
        stripped_line = line.strip()

        if stripped_line == "":
            body_start_index = index + 1
            break

        if ":" not in stripped_line:
            raise ValueError(
                f"Invalid metadata line in {file_path}: '{line}'. "
                "Expected format: key: value"
            )

        key, value = stripped_line.split(":", 1)
        metadata[key.strip().lower()] = value.strip()

    if body_start_index is None:
        raise ValueError(
            f"No blank line found between metadata and body in: {file_path}"
        )

    missing_fields = [
        field for field in REQUIRED_METADATA_FIELDS if field not in metadata
    ]

    if missing_fields:
        raise ValueError(
            f"Missing metadata fields in {file_path}: {missing_fields}"
        )

    body = "\n".join(lines[body_start_index:]).strip()

    if not body:
        raise ValueError(f"Article body is empty: {file_path}")

    article = {
        "file_name": file_path.name,
        "title": metadata["title"],
        "source": metadata["source"],
        "url": metadata["url"],
        "date": metadata["date"],
        "company": metadata["company"],
        "text": body,
    }

    return article


def load_articles(articles_dir: Path = ARTICLES_DIR) -> list[dict[str, Any]]:
    """Load all .txt articles from the articles directory."""
    if not articles_dir.exists():
        raise FileNotFoundError(f"Articles directory not found: {articles_dir}")

    article_files = sorted(articles_dir.glob("*.txt"))

    if not article_files:
        raise FileNotFoundError(f"No .txt files found in: {articles_dir}")

    articles = [parse_article_file(file_path) for file_path in article_files]

    return articles


def save_articles_to_csv(
    articles: list[dict[str, Any]],
    output_path: Path = PROCESSED_PATH,
) -> None:
    """Save parsed articles to a processed CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(articles)
    df.to_csv(output_path, index=False)


def main() -> None:
    articles = load_articles()
    save_articles_to_csv(articles)

    print("Article ingestion complete.")
    print(f"Articles loaded: {len(articles)}")
    print(f"Processed file saved to: {PROCESSED_PATH}")

    print("\nLoaded articles:")
    for article in articles:
        print(f"- {article['company']} | {article['title']}")


if __name__ == "__main__":
    main()
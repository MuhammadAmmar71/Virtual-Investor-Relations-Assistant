import sys

from src.rag.ingest import ingest_documents
from src.utils.embeddings import EmbeddingModelUnavailable


if __name__ == "__main__":
    try:
        report = ingest_documents()
    except EmbeddingModelUnavailable as e:
        print(str(e), file=sys.stderr)
        raise SystemExit(1)
    print("Ingestion complete:")
    print(report)

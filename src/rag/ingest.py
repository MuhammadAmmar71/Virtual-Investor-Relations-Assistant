import hashlib
import json
from pathlib import Path
from typing import Dict, List

import chromadb
import pdfplumber
from pypdf import PdfReader
from src.utils.debug_log import debug_log
from src.utils.embedding_backend import build_embedding_backend, record_embedding_model_used


def _chunk_text(text: str, chunk_size: int = 1200, overlap: int = 180) -> List[str]:
    chunks = []
    i = 0
    while i < len(text):
        chunks.append(text[i : i + chunk_size].strip())
        i += max(1, chunk_size - overlap)
    return [c for c in chunks if c]


def _doc_type(path: Path) -> str:
    p = str(path).lower()
    if "financial_statements" in p:
        return "financial_statement"
    if "annual_report" in p:
        return "annual_report"
    if "quarterly_presentations" in p:
        return "quarterly_presentation"
    return "other"


def _extract_page_text(pdf_path: Path, page_no: int) -> Dict:
    txt = ""
    extractor = "pypdf"
    conf = 1.0
    reader = PdfReader(str(pdf_path))
    try:
        txt = reader.pages[page_no - 1].extract_text() or ""
    except Exception:
        txt = ""

    # Fallback to pdfplumber if pypdf yields weak extraction.
    if len(txt.strip()) < 60:
        try:
            with pdfplumber.open(str(pdf_path)) as pdf:
                alt = (pdf.pages[page_no - 1].extract_text() or "").strip()
                if len(alt) > len(txt):
                    txt = alt
                    extractor = "pdfplumber"
        except Exception:
            pass

    # Mark low-confidence pages (common in slide decks with poor glyph mapping).
    chars = len(txt.strip())
    digits = sum(ch.isdigit() for ch in txt)
    ratio = digits / max(1, chars)
    if chars < 60 or ratio < 0.005:
        conf = 0.45
    return {"text": txt, "extractor": extractor, "confidence": conf}


def ingest_documents(
    data_root: str = "Data Files",
    persist_dir: str = "data/vectorstore",
    embedding_model: str | None = None,
) -> Dict:
    explicit = embedding_model.strip() if embedding_model and embedding_model.strip() else None
    embed_backend, embed_tag = build_embedding_backend(explicit)

    data_root_path = Path(data_root)
    pdfs = sorted(data_root_path.rglob("*.pdf"))

    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection("riyad_ir")
    # #region agent log
    debug_log(
        run_id="post-fix",
        hypothesis_id="H1",
        location="src/rag/ingest.py:77",
        message="Embedding backend selected",
        data={"embedding_tag": embed_tag},
    )
    # #endregion

    all_chunks = []
    low_conf_pages = []
    for pdf in pdfs:
        reader = PdfReader(str(pdf))
        total = len(reader.pages)
        for page_no in range(1, total + 1):
            page_data = _extract_page_text(pdf, page_no)
            text = page_data["text"].strip()
            if not text:
                low_conf_pages.append({"file": str(pdf), "page": page_no, "reason": "empty_text"})
                continue
            if page_data["confidence"] < 0.6:
                low_conf_pages.append({"file": str(pdf), "page": page_no, "reason": "low_conf_text"})
            for idx, ch in enumerate(_chunk_text(text)):
                chunk_id = hashlib.md5(f"{pdf}:{page_no}:{idx}:{ch[:120]}".encode()).hexdigest()
                all_chunks.append(
                    {
                        "id": chunk_id,
                        "text": ch,
                        "meta": {
                            "doc": pdf.name,
                            "path": str(pdf),
                            "doc_type": _doc_type(pdf),
                            "location": f"page_or_slide_{page_no}",
                            "extractor": page_data["extractor"],
                            "extract_confidence": page_data["confidence"],
                            "chunk_id": chunk_id,
                        },
                    }
                )

    if all_chunks:
        texts = [x["text"] for x in all_chunks]
        embeddings = embed_backend.embed_texts(texts)
        if embeddings:
            # #region agent log
            debug_log(
                run_id="post-fix",
                hypothesis_id="H1",
                location="src/rag/ingest.py:123",
                message="Embeddings generated",
                data={"vector_dim": len(embeddings[0]), "chunks_total": len(all_chunks), "tag": embed_tag},
            )
            # #endregion
        collection.upsert(
            ids=[x["id"] for x in all_chunks],
            documents=[x["text"] for x in all_chunks],
            metadatas=[x["meta"] for x in all_chunks],
            embeddings=embeddings,
        )

    report = {
        "documents_indexed": len(pdfs),
        "chunks_indexed": len(all_chunks),
        "embedding_tag": embed_tag,
        "low_conf_pages": low_conf_pages[:500],
        "low_conf_page_count": len(low_conf_pages),
    }
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("data/processed/ingestion_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    record_embedding_model_used(embed_tag)
    return report

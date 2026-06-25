import re
from typing import Dict, List

from src.rag.retrieve import Retriever


NUM_RE = re.compile(r"(?<!\d)(\d{1,3}(?:,\d{3})*(?:\.\d+)?)(?!\d)")


def _extract_numbers(text: str) -> List[float]:
    vals = []
    for m in NUM_RE.findall(text):
        try:
            vals.append(float(m.replace(",", "")))
        except ValueError:
            continue
    return vals


def _select_best_number(text: str, metric_terms: List[str], period_hint: str) -> Dict:
    lower = text.lower()
    period = period_hint.lower().strip()
    best_val = None
    best_score = float("-inf")
    found = []

    for m in NUM_RE.finditer(text):
        raw = m.group(1)
        try:
            val = float(raw.replace(",", ""))
        except ValueError:
            continue

        start, end = m.span(1)
        ctx = lower[max(0, start - 60) : min(len(lower), end + 60)]
        score = 0.0

        # Positive evidence: metric/period/currency-style context.
        if any(t in ctx for t in metric_terms) or any(t in lower for t in metric_terms):
            score += 1.2
        if period and (period in ctx or period in lower):
            score += 1.0
        if any(k in ctx for k in ["sar", "riyal", "million", "billion", "mn", "bn", "%"]):
            score += 0.8

        # Guardrails against common false numbers (year/page/slide references).
        if 1900 <= val <= 2100 and "." not in raw:
            score -= 2.0
        if any(k in ctx for k in ["page", "slide", "note", "table", "figure"]):
            score -= 1.3
        if val < 1 and "%" not in ctx:
            score -= 0.5

        found.append((val, score))
        if score > best_score:
            best_score = score
            best_val = val

    accepted = best_val is not None and best_score >= 0.5
    return {
        "accepted": accepted,
        "value": best_val if accepted else None,
        "score": best_score if best_val is not None else None,
        "all_numbers": [v for v, _ in found],
    }


def _metric_terms(metric: str) -> List[str]:
    terms = [t for t in re.findall(r"[a-z0-9]+", metric.lower()) if len(t) > 2]
    stop = {"what", "was", "the", "and", "for", "from", "with", "which", "quarter"}
    return [t for t in terms if t not in stop]


def _score_candidate(text: str, metric_terms: List[str], period_hint: str, distance: float) -> float:
    lower = text.lower()
    score = 0.0
    score += min(3.0, sum(1.0 for t in metric_terms if t in lower))
    if period_hint and period_hint.lower() in lower:
        score += 2.0
    # Retriever distance is usually lower=better; invert with a small floor.
    score += 1.0 / max(distance, 1e-6)
    return score


def query_financials(metric: str, period_hint: str = "", k: int = 8) -> Dict:
    retriever = Retriever()
    query = f"{metric} {period_hint}".strip()
    hits = retriever.search(query=query, k=k, doc_type="financial_statement")
    # Fallback for metrics often discussed in presentations / annual report narrative.
    if not hits:
        hits = retriever.search(query=query, k=max(k, 12))
    if not hits:
        return {"found": False, "metric": metric, "period_hint": period_hint, "candidates": []}

    candidates = []
    terms = _metric_terms(metric)
    for h in hits:
        pick = _select_best_number(h["text"], terms, period_hint)
        candidates.append(
            {
                "text": h["text"][:800],
                "numbers": pick["all_numbers"][:10],
                "selected_number": pick["value"],
                "selected_number_score": pick["score"],
                "citation": {
                    "doc": h["meta"].get("doc"),
                    "location": h["meta"].get("location"),
                    "chunk_id": h["meta"].get("chunk_id"),
                    "extractor": h["meta"].get("extractor"),
                    "confidence": h["meta"].get("extract_confidence"),
                },
                "distance": h["distance"],
                "score": _score_candidate(h["text"], terms, period_hint, h["distance"]),
            }
        )

    ranked = sorted(candidates, key=lambda c: c["score"], reverse=True)
    best = next((c for c in ranked if c["selected_number"] is not None), None)
    return {
        "found": best is not None,
        "metric": metric,
        "period_hint": period_hint,
        "best_value": best["selected_number"] if best else None,
        "best_candidate": best,
        "candidates": ranked,
    }

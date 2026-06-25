from src.utils.types import AgentResult, Citation


def _format_citation(c: Citation) -> str:
    conf = f", confidence={c.confidence:.2f}" if isinstance(c.confidence, float) else ""
    return f"[Doc: {c.doc}, Location: {c.location}, Chunk: {c.chunk_id}{conf}]"


def synthesize(question: str, quant_result: AgentResult, qual_result: AgentResult) -> AgentResult:
    if quant_result.refused and qual_result.refused:
        return AgentResult(
            answer="I cannot answer this reliably from the provided materials.",
            citations=[],
            refused=True,
            refusal_reason=f"quant={quant_result.refusal_reason};qual={qual_result.refusal_reason}",
        )

    parts = []
    citations = []
    if not quant_result.refused:
        parts.append(f"Quant evidence: {quant_result.answer}")
        citations.extend(quant_result.citations)
    if not qual_result.refused:
        parts.append(f"Management commentary: {qual_result.answer}")
        citations.extend(qual_result.citations)

    unique = []
    seen = set()
    for c in citations:
        key = (c.doc, c.location, c.chunk_id)
        if key not in seen:
            seen.add(key)
            unique.append(c)

    answer = " ".join(parts) + "\n\nCitations:\n" + "\n".join(_format_citation(c) for c in unique)
    return AgentResult(answer=answer, citations=unique, refused=False)

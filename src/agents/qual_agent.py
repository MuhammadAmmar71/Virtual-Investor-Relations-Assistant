from src.rag.retrieve import Retriever
from src.utils.types import AgentResult, Citation


class QualAgent:
    def __init__(self):
        self.retriever = Retriever()

    def answer(self, question: str) -> AgentResult:
        q = question.lower()
        if "projected" in q or "forecast" in q:
            return AgentResult(
                answer="I cannot provide forward-looking projections unless explicitly disclosed in the provided reports.",
                citations=[],
                refused=True,
                refusal_reason="forward_looking_not_found",
            )

        # Prefer annual report and quarterly decks for commentary.
        hits = self.retriever.search(question, k=6)
        hits = [h for h in hits if h["meta"].get("doc_type") in {"annual_report", "quarterly_presentation"}] or hits
        if not hits:
            return AgentResult(
                answer="I could not locate grounded narrative evidence for this question.",
                citations=[],
                refused=True,
                refusal_reason="no_qual_evidence",
            )

        top = hits[:3]
        snippets = [h["text"][:280].replace("\n", " ") for h in top]
        answer = "Based on management disclosures: " + " | ".join(snippets)
        citations = [
            Citation(
                doc=h["meta"].get("doc"),
                location=h["meta"].get("location"),
                chunk_id=h["meta"].get("chunk_id"),
                extractor=h["meta"].get("extractor"),
                confidence=h["meta"].get("extract_confidence"),
            )
            for h in top
        ]
        return AgentResult(answer=answer, citations=citations, refused=False)

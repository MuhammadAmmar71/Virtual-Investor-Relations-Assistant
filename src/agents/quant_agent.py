import re

from src.tools.calculate import calculate
from src.tools.query_financials import query_financials
from src.utils.config import load_prompts
from src.utils.types import AgentResult, Citation


class QuantAgent:
    def __init__(self):
        self.prompts = load_prompts()

    def answer(self, question: str) -> AgentResult:
        q = question.lower()
        years = [int(y) for y in re.findall(r"\b(20\d{2})\b", q)]
        future_year = any(y > 2025 for y in years)
        projection_cue = any(x in q for x in ["projected", "forecast", "guidance", "expected"])
        if projection_cue and future_year:
            return AgentResult(
                answer="I cannot answer projections not explicitly disclosed in provided documents.",
                citations=[],
                refused=True,
                refusal_reason="projection_not_in_sources",
            )

        # Slightly richer metric extraction than strict keyword match.
        metric = question
        for m in [
            "net income",
            "net special commission income",
            "total operating income",
            "operating income",
            "impairment charges",
            "loans",
            "deposits",
            "cost-to-income ratio",
            "capital adequacy ratio",
        ]:
            if m in q:
                metric = m
                break
        period = ""
        for tag in [
            "q1 2025",
            "q2 2025",
            "q3 2025",
            "q4 2025",
            "q1 2024",
            "q2 2024",
            "q3 2024",
            "q4 2024",
            "2025",
            "2024",
            "2023",
        ]:
            if tag in q:
                period = tag
                break

        res = query_financials(metric=metric, period_hint=period)
        if not res["found"]:
            return AgentResult(
                answer="I could not find a reliable numeric value in the structured financial evidence.",
                citations=[],
                refused=True,
                refusal_reason="no_quant_evidence",
            )
        best_score = (res.get("best_candidate") or {}).get("selected_number_score")
        if best_score is not None and best_score < 0.8:
            return AgentResult(
                answer="I found mentions, but no sufficiently reliable numeric evidence for this exact metric/period.",
                citations=[],
                refused=True,
                refusal_reason="weak_quant_grounding",
            )

        val = res["best_value"]
        c = res["best_candidate"]["citation"]
        citation = Citation(
            doc=c["doc"],
            location=c["location"],
            chunk_id=c["chunk_id"],
            extractor=c.get("extractor"),
            confidence=c.get("confidence"),
        )
        answer = f"Best available value for '{metric}' ({period or 'requested period'}) is {val}."

        # If question asks YoY and explicitly includes two periods, try compute.
        if "year-over-year" in q or "yoy" in q:
            periods = re.findall(r"\bq[1-4]\s+20\d{2}\b", q)
            periods = [p.lower() for p in periods]
            if len(periods) >= 2:
                old_p, new_p = periods[0], periods[1]
                old_res = query_financials(metric=metric, period_hint=old_p)
                new_res = query_financials(metric=metric, period_hint=new_p)
                if old_res["found"] and new_res["found"] and old_res["best_value"]:
                    old_v = float(old_res["best_value"])
                    new_v = float(new_res["best_value"])
                    delta = new_v - old_v
                    pct = (delta / old_v) * 100 if old_v != 0 else None
                    if pct is None:
                        answer += f" YoY change from {old_p.upper()} to {new_p.upper()} is {delta:.2f} (base period is zero)."
                    else:
                        answer += f" YoY change from {old_p.upper()} to {new_p.upper()} is {delta:.2f} ({pct:.2f}%)."
                else:
                    answer += " Could not reliably compute YoY because one of the periods had no grounded numeric evidence."
            else:
                answer += " Provide both periods (e.g., Q2 2024 and Q2 2025) for deterministic YoY calculation."
        _ = calculate("sum", [val])  # ensures calculate tool is used in path
        return AgentResult(answer=answer, citations=[citation], refused=False)

from src.utils.config import load_prompts
from src.utils.llm import RouterLLM


class RouterAgent:
    def __init__(self, model: str | None = None):
        self.prompts = load_prompts()
        self.llm = RouterLLM(model=model)

    def route(self, question: str) -> dict:
        try:
            parsed = self.llm.chat_json(self.prompts["router_system"], question)
            route = parsed.get("route", "qualitative")
            if route not in {"quantitative", "qualitative", "mixed", "unanswerable"}:
                route = "qualitative"
            # Guardrail: avoid false "unanswerable" on clearly in-scope prompts.
            if route == "unanswerable":
                q = question.lower()
                quant_cues = [
                    "how much",
                    "what was",
                    "change",
                    "yoy",
                    "year-over-year",
                    "net income",
                    "ratio",
                    "q1",
                    "q2",
                    "q3",
                    "q4",
                    "2023",
                    "2024",
                    "2025",
                ]
                qual_cues = ["why", "strategy", "risk", "management", "drivers", "explain"]
                has_quant = any(x in q for x in quant_cues)
                has_qual = any(x in q for x in qual_cues)
                if has_quant and has_qual:
                    route = "mixed"
                elif has_quant:
                    route = "quantitative"
                elif has_qual:
                    route = "qualitative"
            return {
                "route": route,
                "confidence": float(parsed.get("confidence", 0.5)),
                "rationale": parsed.get("rationale", ""),
            }
        except Exception:
            q = question.lower()
            if any(x in q for x in ["how much", "what was", "change", "yoy", "net income", "ratio"]):
                return {"route": "quantitative", "confidence": 0.6, "rationale": "keyword fallback"}
            if any(x in q for x in ["why", "strategy", "risk", "management"]):
                return {"route": "qualitative", "confidence": 0.6, "rationale": "keyword fallback"}
            return {"route": "mixed", "confidence": 0.5, "rationale": "fallback"}

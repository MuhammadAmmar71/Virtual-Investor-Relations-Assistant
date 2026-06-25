from src.agents.qual_agent import QualAgent
from src.agents.quant_agent import QuantAgent
from src.agents.synthesizer import synthesize
from src.orchestration.router_agent import RouterAgent
from src.utils.types import AgentResult


class IRPipeline:
    def __init__(self, model: str | None = None):
        self.router = RouterAgent(model=model)
        self.quant = QuantAgent()
        self.qual = QualAgent()

    def run(self, question: str) -> dict:
        route = self.router.route(question)
        r = route["route"]
        quant_result = AgentResult(answer="", citations=[])
        qual_result = AgentResult(answer="", citations=[])

        if r == "quantitative":
            quant_result = self.quant.answer(question)
            final = quant_result
        elif r == "qualitative":
            qual_result = self.qual.answer(question)
            final = qual_result
        elif r == "mixed":
            quant_result = self.quant.answer(question)
            qual_result = self.qual.answer(question)
            final = synthesize(question, quant_result, qual_result)
        else:
            final = AgentResult(
                answer="I cannot answer this from available sources and scope.",
                citations=[],
                refused=True,
                refusal_reason="router_unanswerable",
            )

        return {
            "route": route,
            "final": final,
            "quant": quant_result,
            "qual": qual_result,
        }

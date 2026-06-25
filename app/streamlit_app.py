import json
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def _default_router_model() -> str:
    if os.environ.get("OPENROUTER_API_KEY", "").strip():
        return os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    return os.environ.get("OLLAMA_CHAT_MODEL", "qwen3:4b")


from src.orchestration.pipeline import IRPipeline  # noqa: E402


st.set_page_config(page_title="Riyad Bank Virtual IR Assistant", layout="wide")
st.title("Riyad Bank Virtual IR Assistant")
st.caption(
    "Router LLM (OpenRouter or local Ollama) + quant / qual / mixed agents with citations."
)

with st.sidebar:
    st.subheader("System Controls")
    model_name = st.text_input(
        "Router chat model",
        value=_default_router_model(),
        help=(
            "With OPENROUTER_API_KEY set: OpenRouter model id (e.g. openai/gpt-4o-mini). "
            "Otherwise: local Ollama model name (e.g. qwen3:4b). Override with LLM_BACKEND."
        ),
    )
    trace_mode = st.toggle("Show trace mode", value=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

question = st.chat_input("Ask any investor question...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        pipeline = IRPipeline(model=model_name)
        result = pipeline.run(question)
        final = result["final"]
        route = result["route"]

        st.markdown(final.answer)
        st.info(f"Route: **{route['route']}** | confidence: **{route['confidence']:.2f}**")
        if final.refused:
            st.warning(f"Refusal: {final.refusal_reason}")

        if final.citations:
            rows = [
                {
                    "document": c.doc,
                    "location": c.location,
                    "chunk_id": c.chunk_id,
                    "extractor": c.extractor,
                    "confidence": c.confidence,
                }
                for c in final.citations
            ]
            st.subheader("Citations")
            st.dataframe(rows, use_container_width=True)

        if trace_mode:
            with st.expander("Routing + Agent Trace", expanded=False):
                st.code(json.dumps({"route": route}, indent=2), language="json")
                st.markdown("**Quant Agent Output**")
                st.write(result["quant"].answer if result["quant"].answer else "Not invoked")
                st.markdown("**Qual Agent Output**")
                st.write(result["qual"].answer if result["qual"].answer else "Not invoked")

    st.session_state.messages.append({"role": "assistant", "content": final.answer})

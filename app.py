import uuid
import re

import streamlit as st
from langchain_core.messages import HumanMessage

from agent import app as agent_app

st.set_page_config(page_title="SuDu AI Research Agent", page_icon="🔬", layout="wide")

st.title("🔬 Autonomous Research Assistant")
st.markdown(
    "Enter any topic, and watch the agent autonomously search the web and academic "
    "journals to synthesize a comprehensive, cited answer. "
    "Ask follow-up questions — the agent remembers the conversation."
)

with st.sidebar:
    st.header("About the Agent")
    st.markdown("Built with **LangGraph**, **LangChain**, and **Groq (GPT-OSS-120B)**.")
    st.markdown("---")
    st.markdown("**Architecture:**\n1. Planner\n2. Researcher (Web & Arxiv)\n3. Responder")


# --- Session init (split so a missing key can't KeyError the other) ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())


# --- Render chat history ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


def format_citations(text: str) -> str:
    """Normalize citation formatting so Markdown renders cleanly."""
    # Remove stray space between ] and ( — common LLM tic.
    text = re.sub(r"\]\s+\(", "](", text)
    # Wrap `[Author, Year](url)` in parentheses if not already wrapped.
    # Requires a comma + 4-digit year to avoid touching regular markdown links.
    text = re.sub(
        r"(?<!\()\[([A-Z][^\]\n]{2,80},\s*\d{4})\]\(([^)]+)\)(?!\))",
        r"([\1](\2))",
        text,
    )
    return text


# --- Chat input ---
if prompt := st.chat_input(
    "Enter a research topic (e.g., 'Latest breakthroughs in cancer research')"
):
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.status("Agent is reasoning...", expanded=True) as status:
        st.write("Planning research strategy...")

        config = {"configurable": {"thread_id": st.session_state.thread_id}}

        # Reset per-turn fields only. `research_data` and `messages` are
        # checkpointed across turns so follow-ups can recall earlier results.
        inputs = {
            "messages": [HumanMessage(content=prompt)],
            "turn_searches": 0,
            "final_answer": "",
        }

        for output in agent_app.stream(inputs, config=config):
            for node_name, node_output in output.items():
                node_output = node_output or {}

                if node_name == "planner":
                    decision = "search" if node_output.get("pending_query") else "answer"
                    st.write(f"🧠 Planner → {decision}")
                elif node_name == "researcher":
                    st.write("🔍 Researcher executed web and academic searches.")
                elif node_name == "responder":
                    st.write("✍️ Responder synthesized the final answer.")

        status.update(label="Research complete!", state="complete", expanded=False)

        final_state = agent_app.get_state(config).values
        final_answer = final_state.get("final_answer", "") or "(No answer generated.)"

    with st.chat_message("assistant"):
        rendered = format_citations(final_answer)
        st.markdown(rendered)

    st.session_state.messages.append({"role": "assistant", "content": rendered})
import streamlit as st
from agent import app as agent_app
from langchain_core.messages import HumanMessage
import uuid
import re

st.set_page_config(page_title="SuDu AI Research Agent", page_icon="🔬", layout="wide")

st.title("🔬 Autonomous Research Assistant")
st.markdown("Enter any topic, and watch the agent autonomously search the web and academic journals to synthesize a comprehensive, cited answer.")

with st.sidebar:
    st.header("About the Agent")
    st.markdown("Built with **LangGraph**, **LangChain**, and **Groq (GPT-OSS-120B)**.")
    st.markdown("---")
    st.markdown("**Architecture:**\n1. Planner\n2. Researcher (Web & Arxiv)\n3. Responder")
    
# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.thread_id = str(uuid.uuid4())

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Enter a research topic (e.g., 'Latest breakthroughs in cancer research')"):
    # Display user message
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Run the agent with live status updates
    with st.status("Agent is reasoning...", expanded=True) as status:
        st.write("Planning research strategy...")
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        inputs = {"topic": prompt, "research_data": "", "messages": [HumanMessage(content=prompt)]}
        
        # Stream the agent's progress
        for output in agent_app.stream(inputs, config=config):
            for node_name, node_output in output.items():
                if node_name == "planner":
                    st.write("🧠 Planner analyzed the topic.")
                elif node_name == "researcher":
                    st.write("🔍 Researcher executed web and academic searches.")
                elif node_name == "responder":
                    st.write("✍️ Responder synthesized the final answer.")
                    
        status.update(label="Research complete!", state="complete", expanded=False)
            
        # Get the final state
        final_state = agent_app.get_state(config).values
        final_answer = final_state["final_answer"]

    # Display assistant response
    with st.chat_message("assistant"):
        # 1. Fix any missing spaces between ] and (
        final_answer = re.sub(r'\]\s+\(', '](', final_answer)

        # 2. Add parentheses around any citation that looks like [Text](URL) but isn't already wrapped
        # This regex finds [Text](URL) not preceded by ( and not followed by )
        final_answer = re.sub(r'(?<!\()\[([^\]]+)\]\(([^)]+)\)(?!\))', r'([\1](\2))', final_answer)
        st.markdown(final_answer)
    st.session_state.messages.append({"role": "assistant", "content": final_answer})
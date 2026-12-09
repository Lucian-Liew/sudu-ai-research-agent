# Autonomous Research Assistant Agent

An end-to-end, stateful AI agent built with **LangGraph**, **LangChain**, and **Groq**. This agent autonomously plans research strategies, executes web and academic searches, and synthesizes findings into a comprehensive, cited report.

## Live Demo
**[Click here to try the live Streamlit app!](https://sudu-ai-research-agent-fqg7tjrvl4abs6vmg75yl9.streamlit.app/)**

## Architecture (How it works)
This project uses a modern Agentic workflow built with **LangGraph's StateGraph**:

1. **Planner Node:** Analyzes the user's topic and current research. Decides whether to search for more information or proceed to answer.
2. **Researcher Node:** Executes the web (DuckDuckGo) and academic (Arxiv) search tools based on the Planner's query.
3. **Responder Node:** Synthesizes the gathered data into a final, well-cited markdown response.
4. **Conditional Edges:** A router function checks the Planner's decision log to route to the Researcher or the Responder, preventing hallucinated transitions.
5. **State Persistence:** Utilizes LangGraph's `MemorySaver` to maintain conversation history across multiple turns in the UI.

## Tech Stack
- **Framework:** Streamlit
- **Orchestration:** LangGraph, LangChain (LCEL)
- **LLM:** OpenAI GPT-OSS-120B (via Groq API)
- **Tools:** DuckDuckGo Search (`ddgs`), Arxiv (`arxiv`)
- **State Management:** LangGraph `MemorySaver`

## Key Engineering Challenges Solved
- **Infinite Loops & API Rate Limits:** During initial testing, the agent entered an infinite loop, triggering a `429 Too Many Requests` error. I implemented a state-based loop counter (max 2 searches) to force a transition to the Responder, and a `try/except` block to gracefully catch HTTP 429 errors and fallback to the gathered data.
- **Silent Tool Failures:** After fixing the loop, the agent returned empty sources. Debug logging revealed that the `langchain_community` Arxiv wrapper was broken. I resolved this by replacing it with the native `arxiv` Python package and installing the missing `ddgs` backend for DuckDuckGo.
- **Query Duplication:** The agent was duplicating its search query due to a string parsing flaw in the state. I rewrote the string extraction logic in the `researcher_node` to properly isolate the planner's query.

## How to Run Locally
1. Clone this repository.
2. Install the required packages:
   ```bash
   pip install -r requirements.txt
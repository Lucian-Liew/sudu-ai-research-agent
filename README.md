# Autonomous Research Assistant Agent

An end-to-end, stateful AI agent built with **LangGraph**, **LangChain**, and **Groq**. This agent autonomously plans research strategies, executes web and academic searches, and synthesizes findings into a comprehensive, cited report.

## Live Demo
**[Click here to try the live Streamlit app!](https://sudu-ai-research-agent-fqg7tjrvl4abs6vmg75yl9.streamlit.app/)**

## Architecture (How it works)
This project uses a modern Agentic workflow built with **LangGraph's StateGraph**:

1. **Planner Node:** Analyzes the user's topic and current research. Decides whether to search for more information or proceed to answer.
2. **Researcher Node:** Executes the web (DuckDuckGo) and academic (Arxiv) search tools based on the Planner's query.
3. **Responder Node:** Synthesizes the gathered data into a final, well-cited markdown response.
4. **Conditional Edges:** A router function checks the explicit `pending_query` state variable to deterministically route to the Researcher or the Responder, preventing hallucinated transitions.
5. **State Persistence:** Utilizes LangGraph's `MemorySaver` and a custom `TypedDict` to maintain conversation history (`messages`) and accumulated research (`research_data`) across multiple turns.

## Tech Stack
- **Frontend:** Streamlit
- **Orchestration:** LangGraph, LangChain (LCEL)
- **LLM:** OpenAI GPT-OSS-120B (via Groq API)
- **Tools:** DuckDuckGo Search (`ddgs`), Arxiv (`arxiv`)
- **State Management:** LangGraph `MemorySaver`

## Key Engineering Challenges Solved
- **The "Goldfish" Memory Bug (State Persistence):** Initially, the agent failed on multi-turn follow-ups (e.g., "what did we discuss?"). I discovered that the frontend was accidentally overwriting the checkpointed state with `""` on every invoke. Furthermore, the Responder node hard-failed on empty research instead of checking chat history. I fixed this by implementing a per-turn search counter (`turn_searches`) instead of wiping the data, and adding a history-fallback mechanism in the Responder node.
- **Infinite Loops & API Rate Limits:** During testing, the agent entered an infinite loop, triggering a `429 Too Many Requests` error. I implemented a state-based loop counter (max 2 searches per turn) to force a transition to the Responder, and `try/except` blocks to gracefully catch HTTP 429 errors and fallback to the gathered data.
- **Silent Tool Failures & Query Duplication:** After fixing the loop, the agent returned empty sources. Debug logging revealed that the `langchain_community` Arxiv wrapper was broken. I resolved this by replacing it with the native `arxiv` Python package. I also rewrote the string extraction logic to preserve query casing (e.g., acronyms like GPT-4o) and prevent duplication.

## Project Structure
```text
├── agent.py          # LangGraph state, nodes, tools, and graph compilation
├── app.py            # Streamlit UI and frontend state management
├── requirements.txt  # Python dependencies
└── .env.example      # Example environment variables (Groq API Key)

## How to Run Locally
1. Clone the repository.
2. Install the required packages.
   ```bash
   pip install -r requirements.txt
3. Set up your API key. Create a .env file in the root directory and add your Groq API key.
   ```bash
   GROQ_API_KEY=your_groq_api_key_here
4. Run the Streamlit app.
   ```bash
   streamlit run app.py

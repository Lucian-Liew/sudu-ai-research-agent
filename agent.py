import time
from typing import TypedDict, Annotated, Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages

import arxiv
from ddgs import DDGS

load_dotenv()


# --- 1. State ---
class AgentState(TypedDict):
    # add_messages appends new messages to history automatically.
    messages: Annotated[list, add_messages]

    # Accumulates across the whole thread (not reset per turn) — this is what
    # lets the responder recall earlier findings on follow-up questions.
    research_data: str

    # Reset to 0 at the start of each user turn (per-turn search budget).
    turn_searches: int

    # Set by planner when it wants to search; consumed (cleared) by researcher.
    # Using an explicit flag avoids the fragile "string contains SEARCH" routing.
    pending_query: Optional[str]

    # Latest answer for this turn (reset on each invoke).
    final_answer: str


MAX_SEARCHES_PER_TURN = 2


# --- 2. Tools ---
def search_web(query: str) -> str:
    try:
        results = DDGS().text(query, max_results=3)
        if not results:
            return "No web results found."

        output = []
        for r in results:
            href = r["href"]
            if not href.startswith("http"):
                continue

            domain = href.split("/")[2].replace("www.", "")
            output.append(
                f"Source: {domain}\nTitle: {r['title']}\n"
                f"URL: {href}\nSnippet: {r['body']}"
            )

        return "\n\n".join(output) if output else "No valid web links found."
    except Exception as e:
        return f"Web search failed: {e}"


def search_arxiv(query: str) -> str:
    try:
        client = arxiv.Client()
        search = arxiv.Search(query=query, max_results=3)
        results = list(client.results(search))

        if not results:
            return "No academic papers found."

        output = []
        for r in results:
            first_author = r.authors[0].name.split()[-1] if r.authors else "Unknown"
            year = r.published.year if r.published else "Unknown"
            output.append(
                f"Source: Arxiv\nAuthor: {first_author}\nYear: {year}\n"
                f"Title: {r.title}\nURL: {r.entry_id}\n"
                f"Summary: {r.summary[:200]}..."
            )

        return "\n\n".join(output)
    except Exception as e:
        return f"Arxiv search failed: {e}"


# --- 3. LLM + Nodes ---
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)


def planner_node(state: AgentState):
    """Decide: SEARCH for new external info, or ANSWER from what we already know."""
    print("--- PLANNER ---")

    research_data = state.get("research_data", "")
    turn_searches = state.get("turn_searches", 0)

    # Guardrail: max searches per user turn (prevents infinite research loops).
    if turn_searches >= MAX_SEARCHES_PER_TURN:
        print("-> Max research reached for this turn. Forcing ANSWER.")
        return {"pending_query": None}

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a research planner. Decide the next action.\n\n"
         "RULES:\n"
         "1. If the user's latest message asks you to SUMMARIZE, RECALL, EXPLAIN, or DISCUSS "
         "anything already present in the conversation history OR the research data, "
         "output exactly: ANSWER\n"
         "2. Only output a search if you need genuinely NEW external information.\n"
         "3. If you need to search, output exactly: `SEARCH: <query>`. "
         "Preserve the original casing of proper nouns, acronyms, and technical terms "
         "(e.g. GPT-4o, llama.cpp, CRISPR-Cas9). Do not add any other text.\n"
         "4. You may search at most twice per user turn."),
        MessagesPlaceholder(variable_name="messages"),
        ("human", "Research data so far:\n{research_data}"),
    ])
    chain = prompt | llm

    try:
        # Truncate history to last 6 messages to stay under Groq's TPM limits.
        recent_messages = state["messages"][-6:]
        res = chain.invoke({
            "messages": recent_messages,
            "research_data": research_data or "(none yet)",
        }).content.strip()
    except Exception as e:
        print(f"\n[PLANNER ERROR]: {e}")
        # Graceful: skip research this step and let the responder use what we have.
        return {"pending_query": None}

    print(f"-> Planner decision: {res}")

    # Strict prefix parse — preserves query casing, ignores accidental "SEARCH" substrings.
    if res.upper().startswith("SEARCH:"):
        query = res.split(":", 1)[1].strip()
        if not query:
            return {"pending_query": None}
        return {
            "pending_query": query,
            "turn_searches": turn_searches + 1,
            "research_data": research_data + f"\n[SEARCH]: {query}",
        }

    return {"pending_query": None}


def researcher_node(state: AgentState):
    """Execute tools against the query chosen by the planner."""
    print("--- RESEARCHER ---")

    query = state.get("pending_query") or ""
    if not query:
        return {"pending_query": None}

    print(f"-> Tool execution for query: '{query}'")

    web_res = search_web(query)
    arxiv_res = search_arxiv(query)

    new_research = (
        f"\n--- Web results for '{query}' ---\n{web_res}\n"
        f"--- Academic results for '{query}' ---\n{arxiv_res}"
    )

    return {
        "research_data": state.get("research_data", "") + new_research,
        "pending_query": None,
    }


def responder_node(state: AgentState):
    """Synthesize the final answer using BOTH history and accumulated research."""
    print("--- RESPONDER ---")

    research_data = state.get("research_data", "").strip()
    has_history = len(state.get("messages", [])) > 1  # more than just this turn's Human

    # Graceful failure path: no research AND no conversation to fall back on.
    if not research_data and not has_history:
        msg = (
            "I couldn't find any relevant information for that. "
            "Could you try rephrasing or checking the spelling?"
        )
        return {"final_answer": msg, "messages": [AIMessage(content=msg)]}

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are an expert research assistant.\n"
         "Answer the user's latest question using BOTH the conversation history AND "
         "the provided research data.\n\n"
         "CASES:\n"
         "- If the user asks about the conversation (e.g. 'what were we discussing', "
         "'summarize that', 'what was the second source'), answer from the conversation history.\n"
         "- If the user asks a factual question, use the research data and cite sources.\n\n"
         "CITATIONS:\n"
         "Cite sources inline as ([Author/Org, Year](URL)).\n"
         "Do not put a space between `]` and `(`. Use all relevant sources."),
        MessagesPlaceholder(variable_name="messages"),
        ("human", "Research data:\n{research_data}"),
    ])
    chain = prompt | llm

    try:
        recent_messages = state["messages"][-6:]
        answer = chain.invoke({
            "messages": recent_messages,
            "research_data": research_data
                or "(none this turn — answer from conversation history)",
        }).content

        if not answer.strip():
            answer = (
                "I was unable to synthesize an answer from the available information. "
                "Please try rephrasing your question."
            )
    except Exception as e:
        print(f"\n[RESPONDER ERROR]: {e}")
        answer = f"I hit an error generating the answer: {e}"

    return {"final_answer": answer, "messages": [AIMessage(content=answer)]}


# --- 4. Graph ---
def router(state: AgentState):
    """Route based on an explicit state flag, not substring matching."""
    return "researcher" if state.get("pending_query") else "responder"


workflow = StateGraph(AgentState)

workflow.add_node("planner", planner_node)
workflow.add_node("researcher", researcher_node)
workflow.add_node("responder", responder_node)

workflow.set_entry_point("planner")

workflow.add_conditional_edges(
    "planner",
    router,
    {"researcher": "researcher", "responder": "responder"},
)

workflow.add_edge("researcher", "planner")
workflow.add_edge("responder", END)

memory = MemorySaver()
app = workflow.compile(checkpointer=memory)


# --- 5. CLI Demo ---
if __name__ == "__main__":
    config = {"configurable": {"thread_id": "cli-test-run"}}

    print("=============================================")
    print("🤖 Welcome to the Research Assistant Agent!")
    print("Type 'exit' or 'quit' to stop.")
    print("=============================================\n")

    while True:
        user_input = input("\nEnter a research topic: ")

        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        if not user_input.strip():
            continue

        print("\n[Processing...]")

        # IMPORTANT: reset only the per-turn fields. `research_data` and
        # `messages` stay checkpointed so follow-ups can reference them.
        inputs = {
            "messages": [HumanMessage(content=user_input)],
            "turn_searches": 0,
            "final_answer": "",
        }

        for _ in app.stream(inputs, config=config):
            pass

        final_state = app.get_state(config).values
        print("\n=== FINAL ANSWER ===")
        print(final_state.get("final_answer", ""))
        print("====================")
import os
from typing import TypedDict, Annotated, List
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import ArxivAPIWrapper
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
import time
import arxiv
from ddgs import DDGS

load_dotenv()

# --- 1. Define State ---
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], "The chat history"]
    topic: str
    research_data: str
    final_answer: str

# --- 2. Define Tools ---
def search_web(query: str) -> str:
    try:
        results = DDGS().text(query, max_results=5)
        if not results:
            return "No web results found."
        
        output = []
        for r in results:
            href = r['href']
            # Skip bad relative links from DuckDuckGo
            if not href.startswith('http'):
                continue 
                
            domain = href.split('/')[2].replace('www.', '')
            output.append(f"Source: {domain}\nTitle: {r['title']}\nURL: {href}\nSnippet: {r['body']}")
        
        return "\n\n".join(output) if output else "No valid web links found."
    except Exception as e:
        return f"Web search failed: {e}"

def search_arxiv(query: str) -> str:
    try:
        client = arxiv.Client()
        search = arxiv.Search(query=query, max_results=5)
        results = list(client.results(search))
        
        if not results:
            return "No academic papers found."
            
        output = []
        for r in results:
            first_author = r.authors[0].name.split()[-1] if r.authors else "Unknown"
            year = r.published.year if r.published else "Unknown"
            output.append(f"Source: Arxiv\nAuthor: {first_author}\nYear: {year}\nTitle: {r.title}\nURL: {r.entry_id}\nSummary: {r.summary[:300]}...")
        
        return "\n\n".join(output)
    except Exception as e:
        return f"Arxiv search failed: {e}"

# --- 3. Define Nodes ---
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

def planner_node(state: AgentState):
    """Decides if we need more research or if we can answer."""
    print("--- PLANNER ---")
    
    # GUARDRAIL 1: Stop infinite loops
    search_count = state["research_data"].count("[Planner decided to search]")
    if search_count >= 2:
        print("-> Max research reached. Forcing ANSWER.")
        return {}

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a research planner. Given the topic and current research, decide the next action.\n"
                   "IMPORTANT: If the topic contains spelling mistakes (e.g., 'brrain' instead of 'brain'), infer the correct word and use the CORRECT spelling in your search query.\n"
                   "If you need more info, output exactly 'SEARCH: ' followed by the search query.\n"
                   "If you have enough info, output exactly 'ANSWER'.\n"
                   "Do not search more than twice."),
        ("human", "Topic: {topic}\nCurrent Research: {research_data}")
    ])
    chain = prompt | llm
    
    # GUARDRAIL 2: Graceful error handling
    try:
        res = chain.invoke({"topic": state["topic"], "research_data": state["research_data"]}).content
        print(f"-> Planner decision: {res}")
        
        if "SEARCH" in res.upper():
            query = res.upper().replace("SEARCH:", "").replace("SEARCH", "").strip()
            return {"research_data": state["research_data"] + f"\n[Planner decided to search]: {query}"}
        else:
            return {}
            
    except Exception as e:
        print(f"\n[API ERROR]: {e}")
        if "429" in str(e) or "Too Many Requests" in str(e):
            print("-> Rate limit hit! Waiting 5 seconds before retrying...")
            time.sleep(5) 
            # Fallback: Just answer with what we have so we don't crash
            print("-> Moving to Responder with current data to prevent crash.")
            return {} 
        else:
            print("-> Unknown API error. Moving to Responder.")
            return {}


def researcher_node(state: AgentState):
    """Executes the tools based on planner's decision."""
    print("--- RESEARCHER ---")
    
    # Extract only the latest search query properly
    raw_data = state["research_data"]
    # Split by the last occurrence of the planner marker
    latest_log = raw_data.split("[Planner decided to search]:")[-1]
    # Get the first line (which is the actual query) and clean it
    query = latest_log.split("\n")[0].replace("SEARCH:", "").strip()
    
    print(f"-> Tool execution for query: '{query}'")
    
    web_res = search_web(query)
    arxiv_res = search_arxiv(query)
    
    new_research = f"\n--- Web Results for '{query}' ---\n{web_res}\n--- Academic Results ---\n{arxiv_res}"
    
    return {"research_data": state["research_data"] + new_research}

def responder_node(state: AgentState):
    """Generates the final answer with sources."""
    print("--- RESPONDER ---")
    
    # If research data is completely empty or just error messages, short-circuit
    if not state["research_data"].strip() or "failed" in state["research_data"] and "Title:" not in state["research_data"]:
         return {"final_answer": "I couldn't find any relevant information for that topic. Could you try rephrasing or checking your spelling?"}

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert research assistant. Answer the user's topic using the provided research.\n"
                   "CRITICAL INSTRUCTIONS:\n"
                   "1. You MUST cite your sources using inline academic citations formatted as Markdown links.\n"
                   "2. Format them EXACTLY like this, with parentheses around the whole citation: ([Author/Org, Year](URL)).\n"
                   "3. Do NOT put a space between the closing bracket and the opening parenthesis. It must be `](`\n"
                   "4. You must use ALL relevant sources provided in the research data.\n"
                   "Example: The sky is blue ([Smith, 2024](https://example.com))."),
        ("human", "Topic: {topic}\nResearch Data: {research_data}")
    ])
    chain = prompt | llm
    
    try:
        answer = chain.invoke({"topic": state["topic"], "research_data": state["research_data"]}).content
        # Fallback if the LLM still manages to generate an empty string
        if not answer.strip():
            answer = "I was unable to synthesize an answer from the search results. Please try a different query."
        return {"final_answer": answer}
    except Exception as e:
        print(f"\n[RESPONDER ERROR]: {e}")
        return {"final_answer": f"Error generating response: {e}"}

# --- 4. Build the Graph ---
def router(state: AgentState):
    # If the planner just did a search, route to researcher
    if "[Planner decided to search]" in state["research_data"].split("\n")[-1]:
        return "researcher"
    return "responder"

workflow = StateGraph(AgentState)

workflow.add_node("planner", planner_node)
workflow.add_node("researcher", researcher_node)
workflow.add_node("responder", responder_node)

workflow.set_entry_point("planner")

# Conditional edge: planner decides the next step
workflow.add_conditional_edges(
    "planner",
    router,
    {
        "researcher": "researcher",
        "responder": "responder"
    }
)

# Loop back to planner after research
workflow.add_edge("researcher", "planner")
workflow.add_edge("responder", END)

# Memory for state persistence across turns
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

# --- 5. Run Demo ---
if __name__ == "__main__":
    config = {"configurable": {"thread_id": "test-run-1"}}
    
    print("Welcome to the Research Assistant Agent!")
    user_input = input("Enter a research topic: ")
    
    inputs = {"topic": user_input, "research_data": "", "messages": [HumanMessage(content=user_input)]}
    
    # Run the graph
    for output in app.stream(inputs, config=config):
        for key, value in output.items():
            pass # The print statements in the nodes handle the output
            
    final_state = app.get_state(config).values
    print("\n=== FINAL ANSWER ===")
    print(final_state["final_answer"])
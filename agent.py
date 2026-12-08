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
        return DuckDuckGoSearchRun().run(query)
    except Exception as e:
        return f"Web search failed: {e}"

def search_arxiv(query: str) -> str:
    try:
        return ArxivAPIWrapper(top_k_results=2).run(query)
    except Exception as e:
        return f"Arxiv search failed: {e}"

# --- 3. Define Nodes ---
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

def planner_node(state: AgentState):
    """Decides if we need more research or if we can answer."""
    print("--- PLANNER ---")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a research planner. Given the topic and current research, decide the next action.\n"
                   "If you need more info, output exactly 'SEARCH' followed by the search query.\n"
                   "If you have enough info, output exactly 'ANSWER'."),
        ("human", "Topic: {topic}\nCurrent Research: {research_data}")
    ])
    chain = prompt | llm
    res = chain.invoke({"topic": state["topic"], "research_data": state["research_data"]}).content
    
    if res.startswith("SEARCH"):
        query = res.replace("SEARCH", "").strip()
        return {"research_data": state["research_data"] + f"\n[Planner decided to search]: {query}"}
    else:
        return {}

def researcher_node(state: AgentState):
    """Executes the tools based on planner's decision."""
    print("--- RESEARCHER ---")
    # Extract the latest search query from the state
    latest_log = state["research_data"].split("\n")[-1]
    query = latest_log.replace("[Planner decided to search]:", "").strip()
    
    web_res = search_web(query)
    arxiv_res = search_arxiv(query)
    
    new_research = f"\n--- Web Results for '{query}' ---\n{web_res}\n--- Academic Results ---\n{arxiv_res}"
    return {"research_data": state["research_data"] + new_research}

def responder_node(state: AgentState):
    """Generates the final answer with sources."""
    print("--- RESPONDER ---")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert research assistant. Answer the user's topic using the provided research.\n"
                   "You MUST cite your sources (e.g., [Web] or [Arxiv]) at the end of your answer."),
        ("human", "Topic: {topic}\nResearch Data: {research_data}")
    ])
    chain = prompt | llm
    answer = chain.invoke({"topic": state["topic"], "research_data": state["research_data"]}).content
    return {"final_answer": answer}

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
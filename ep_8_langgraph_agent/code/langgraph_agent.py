from __future__ import annotations
import os 
from rich import print 
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, ToolMessage, SystemMessage
from langgraph.graph import StateGraph,START,END,MessagesState
from langgraph.prebuilt import ToolNode,tools_condition
from langchain_groq import ChatGroq as init_chat_model

load_dotenv(override=True)
groq_api_key = os.getenv("GROQ_API_KEY")
# Using the model confirmed available on your account
groq_model = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")

@tool
def calculator(expression: str) -> str:
    """Evaluate basic arithmetic, e.g. '1240000000/2'.
    
    Args:
        expression: The mathematical expression string to evaluate.
    """
    allowed = set("0123456789+-*/().e")
    if not set(expression) <= allowed:
        return "Error: only basic arithmetic allowed."
    try:
        return str(eval(expression))  # safe: restricted charset
    except Exception:
        return "Error: invalid expression."

@tool
def search(query: str) -> str:
    """Look up a fact (mocked for the demo).
    
    Args:
        query: The search keywords or question.
    """
    facts = {
        "population of japan": "Japan's population is about 124 million.",
        "population of india": "India's population is about 1.43 billion.",
    }
    for k, v in facts.items():
        if k in query.lower():
            return v
    return "No result found (mocked search)."       

tools=[search,calculator]
llm_with_tools = init_chat_model( groq_api_key=groq_api_key,
    model_name=groq_model,
    temperature=0.2).bind_tools(tools)
SYSTEM = SystemMessage(content="You are a helpful agent, use tool when needed, then answer clearly")

def agent_node(state: MessagesState) -> dict:
    response = llm_with_tools.invoke([SYSTEM, *state["messages"]])
    return {"messages": [response]}

def build_agent():
    graph = StateGraph(MessagesState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")

    return graph.compile()


#def build_agent_prebuild():
    #from langchain.agents import create_agent
    #return create_agent()    
   
def main():
   # app = build_agent()
   # question = "hi can you tell me about your self"
   # print(f"[bold cyan]Que:[/bold cyan] {question}\n")
   # result = app.invoke({"messages": [HumanMessage(content=question)]})
   # print(f"[bold magenta]Ans:[/bold magenta] {result['messages'][-1].content}")


    app = build_agent()
    #app=build_agent_prebuild()


    question = "what is the population of japan divided by 2"
    print(f"[bold cyan]Que:[/bold cyan] {question}\n")
    for chunk in app.stream({"messages": [{"role": "user", "content": question}]}, stream_mode="values"):
        msg = chunk["messages"][-1]
        if msg.__class__.__name__ == "HumanMessage":
            continue
        if getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                print(f"[bold yellow]Tool Call:[/bold yellow] {tc['name']} {tc['args']}\n")

        elif msg.__class__.__name__ == "ToolMessage":
            print(f"[bold green]Tool Result:[/bold green] {msg.content}")
        elif msg.content:
            print(f"[bold magenta]Ans:[/bold magenta] {msg.content}")    




if __name__ == "__main__":
    main()

    #app = build_agent()
   # png_bytes = app.get_graph().draw_mermaid_png()
   # output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent_graph.png")
   # with open(output_path, "wb") as f:
   #     f.write(png_bytes)
   # print(f"[bold green]Flowchart saved to:[/bold green] {output_path}")


     
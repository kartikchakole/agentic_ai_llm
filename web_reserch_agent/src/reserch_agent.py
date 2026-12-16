from __future__ import annotations

import ipaddress
import os 
import socket
from urllib.parse import urlparse
import httpx

from rich import print
from dotenv import load_dotenv,find_dotenv
from langchain_core.tools import tool
from langchain.messages import HumanMessage,SystemMessage,ToolMessage
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph,START,MessagesState
from langgraph.prebuilt import ToolNode,tools_condition
from langchain_groq import ChatGroq as init_chat_model

load_dotenv(override=True)
groq_api_key = os.getenv("GROQ_API_KEY")
from langchain_community.document_loaders.youtube import ALLOWED_SCHEMES
# Using the model confirmed available on your account
groq_model = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
TIMEOUT_S = 10
MAX_BYTES = 200_000
ALLOWED_PORTS={80,443}
ALLOWED_SCHEMES={'http','https'}

@tool
def serch(query: str) -> str:
    """search the web and return top result title, URL, content snippet, raw_content"""
    if os.getenv("TAVILY_API_KEY"):
        from langchain_tavily import TavilySearch
        return str(TavilySearch(max_results=4).invoke(query))
    return "set TAVILY_API_KEY in .env for real search"  

def is_safe_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except Exception:
        return False
    # 2a - scheme + port allow-list
    if parsed.scheme not in ALLOWED_SCHEMES:
        return False
    host = parsed.hostname
    if not host:
        return False
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if port not in ALLOWED_PORTS:
        return False
    # 2b - resolve the host and reject ANY private/loopback/reserved IP
    #      (this blocks localhost, 169.254.169.254 metadata, DNS tricks, etc.)
    try:
        infos = socket.getaddrinfo(host, port)    
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast or ip.is_unspecified):
            return False
    return True

@tool
def read_url(url:str) ->str:
    """fetch and text readable text from public web page URL."""
    if not is_safe_url(url):
        return "BLOCKED: url failed safety check"
    try:
        with httpx.client(timeout=TIMEOUT_S,follow_redirects=True) as client:
            resp=client.get(url)
            resp.raise_for_status()
            return resp.text[:MAX_BYTES]
    except Exception as e:
        return f"could not read url ({type(e).__name__})" 

tools=[serch,read_url]
llm_with_tools=init_chat_model(groq_api_key=groq_api_key,model=groq_model).bind_tools(tools)
SYSTEM=SystemMessage(content=("You are a web research agent.\n"
"- If the user provides a URL, call read_url on it directly (do not search first).\n"
"- Otherwise, call search first. If the search snippets already answer the question, "
"answer directly; only call read_url if you need deeper details (at most 1-2 pages).\n"
"- If read_url fails or is blocked, do not keep retrying-report what could not be read.\n"
"- ALWAYS list the source URLs you used as citations."))


def agent_node(state:MessagesState)->dict:
    return {"messages":(llm_with_tools.invoke([SYSTEM,*state["messages"]]))}

def build():
    graph=StateGraph(MessagesState)
    graph.add_node("agent",agent_node)
    graph.add_node("tools",ToolNode(tools))


    graph.add_edge(START,"agent")
    graph.add_conditional_edges("agent",tools_condition)
    graph.add_edge("tools","agent")

    return graph.compile()

def main()->None:
    web_serch_agent=build()
    question="what is the price of gold in india ?"
    print(f"[bold cyan]Que:[/bold cyan] {question}\n")
    result = web_serch_agent.invoke({'messages': [{"role": "user", "content": question}]})
    print(f"[bold magenta]Ans:[/bold magenta] {result['messages'][-1].content}")

if __name__=="__main__":
    main()    

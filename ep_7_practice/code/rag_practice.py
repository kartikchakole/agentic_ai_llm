import os
from pathlib import Path
from dotenv import load_dotenv
from rich import print

# LangChain Document and Loader
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader

# Text Splitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Embedding Model & Vector Store
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

# Agent, Tool, and Messages
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, ToolMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

load_dotenv(override=True)

# 1. Resolve relative path correctly so running from any directory works
CURRENT_DIR = Path(__file__).parent
DATA_PATH = CURRENT_DIR.parent / "data" / "titan_project_documentation.txt"

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Documentation file not found at: {DATA_PATH}")

loader = TextLoader(str(DATA_PATH), encoding="utf-8")
raw_documents = loader.load()

# 2. Text Splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=250,
    chunk_overlap=50
)
doc_chunks = text_splitter.split_documents(raw_documents)

# 3. Embedding Model (correct parameter: model)
embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# 4. Build FAISS Vector Store (correct method: from_documents)
vector_store = FAISS.from_documents(
    documents=doc_chunks,
    embedding=embedding_model
)

# 5. Create Retriever (correct parameter: search_kwargs)
retriever = vector_store.as_retriever(search_kwargs={"k": 2})

# 6. Define the RAG Tool
@tool
def search_company_knowledge(query: str) -> str:
    """Search internal company documentation and wiki regarding Project Titan,
    its security guidelines, timeouts, architectures, and deployments.
    
    Args:
        query: The specific question or search keywords.
    """
    results = retriever.invoke(query)
    if not results:
        return "No relevant documentation found."
    
    combined_context = []
    for doc in results:
        source = doc.metadata.get("source", "unknown")
        combined_context.append(f"[Source: {source}]\n{doc.page_content.strip()}")
        
    return "\n\n---\n\n".join(combined_context)

rag_tools = [search_company_knowledge]

# 7. Initialize Groq LLM
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="qwen/qwen3.8-27b",
    temperature=0.1
)

system_prompt = (
    "You are an expert internal AI assistant. "
    "For general questions (like greetings), answer directly. "
    "For any questions about internal company projects, Project Titan, security, "
    "or deadlines, ALWAYS search internal documentation first using your tool "
    "and cite the source in your final response."
)

# 8. Create Agentic RAG Graph
agent_app = create_react_agent(
    model=llm,
    tools=rag_tools,
    prompt=system_prompt
)

def ask_agent(query: str):
    print(f"\n[bold cyan]══════════════════════════════════════════════════[/bold cyan]")
    print(f"[bold cyan]User Question:[/bold cyan] {query}")
    print(f"[bold cyan]══════════════════════════════════════════════════[/bold cyan]\n")
    
    inputs = {"messages": [HumanMessage(content=query)]}
    
    for event in agent_app.stream(inputs, stream_mode="values"):
        last_message = event["messages"][-1]
        
        # 1. If LLM decides to call the RAG tool
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            for tc in last_message.tool_calls:
                print(f"[bold yellow]🧠 Thought:[/bold yellow] Need to retrieve internal data.")
                print(f"[yellow]⚡ Action:[/yellow] Calling [bold]{tc['name']}[/bold] with query='{tc['args'].get('query', '')}'")
        
        # 2. When the tool returns retrieved chunks
        elif last_message.type == "tool":
            print(f"[dim green]✔ Observation:[/dim green] Retrieved {len(last_message.content)} characters of context from FAISS.\n")
        
        # 3. When the LLM outputs the final answer
        elif last_message.type == "ai" and not last_message.tool_calls:
            print(f"[bold green]🤖 Final Answer:[/bold green]\n{last_message.content}")

def main():
    # Test 1: General greeting (no tool needed)
    ask_agent("Hello! Can you introduce yourself?")

    # Test 2: Project Titan question (requires RAG retrieval)
    ask_agent("When was Project Titan launched and what is its internal code-name?")

if __name__ == "__main__":
    main()

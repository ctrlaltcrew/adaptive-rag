import os
from dotenv import load_dotenv
from typing import List, TypedDict
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END
from rich.console import Console
from rich.panel import Panel

# Import Ollama models
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings

# --- 1. SETUP ---
load_dotenv()
console = Console()
console.print(Panel("[bold green]Initializing Adaptive RAG System...[/bold green]", title="System Status", border_style="green"))

llm = ChatOllama(model="llama3:8b", temperature=0)
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# --- 2. VECTOR STORE ---
def create_retriever():
    console.print("[cyan]Step 1: Creating Vector Store...[/cyan]")
    loader = WebBaseLoader(web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",))
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
    console.print("[green]Vector Store created successfully.[/green]\n")
    return vectorstore.as_retriever(search_kwargs={"k": 3})

retriever = create_retriever()

# --- 3. STATE DEFINITION ---
class GraphState(TypedDict):
    question: str
    documents: List[Document]
    generation: str
    iterations: int
    rewrite_reason: str

# --- 4. GRAPH NODES ---
def retrieve(state: GraphState) -> GraphState:
    question = state["question"]
    iterations = state.get("iterations", 0) + 1
    console.print(f"\n[bold yellow]--- Iteration {iterations} ---[/bold yellow]")
    console.print(f"[cyan]Step 2: Retrieving documents for:[/cyan] '{question}'")
    documents = retriever.invoke(question)
    return {**state, "documents": documents, "iterations": iterations}

def grade_documents(state: GraphState) -> GraphState:
    console.print("[cyan]Step 3: Grading retrieved documents...[/cyan]")
    question = state["question"]
    documents = state["documents"]
    doc_texts = "\n\n---\n\n".join([d.page_content for d in documents])
    prompt = f"""You are a grader assessing the relevance of retrieved documents to a user question.
User's question: "{question}"
Retrieved documents:
---
{doc_texts}
---
Is there enough information to answer? Answer with 'yes' or 'no' only."""
    response = llm.invoke(prompt)
    grade = response.content.strip().lower()
    if "yes" in grade:
        console.print("[green]Decision: Documents are relevant. Proceeding to generation.[/green]")
        return {**state, "rewrite_reason": "Relevant"}
    else:
        console.print("[bold red]Decision: Documents are not relevant. Proceeding to rewrite.[/bold red]")
        return {**state, "rewrite_reason": "Irrelevant documents"}

def rewrite(state: GraphState) -> GraphState:
    console.print("[cyan]Step 4: Rewriting the question...[/cyan]")
    question = state["question"]
    prompt = f"""You are a query rewriting expert. The current question failed to retrieve relevant documents.
Original question: {question}
Rewrite it to be clearer or more specific. Output only the new question."""
    rewritten_question = llm.invoke(prompt).content.strip()
    console.print(f"[magenta]Rewritten Question:[/magenta] '{rewritten_question}'")
    return {**state, "question": rewritten_question}

def generate(state: GraphState) -> GraphState:
    console.print("\n[cyan]Step 5: Generating final answer...[/cyan]")
    question = state["question"]
    documents = state["documents"]
    doc_texts = "\n\n".join([d.page_content for d in documents])
    prompt = f"""You are an expert Q&A assistant. Answer the user's question using only this context:
Context:
{doc_texts}
Question: {question}
Give a clear and concise answer."""
    generation = llm.invoke(prompt).content.strip()
    return {**state, "generation": generation}

def cannot_answer(state: GraphState) -> GraphState:
    console.print("[bold red]\nStep 5: Ending loop. No relevant answer found after multiple attempts.[/bold red]")
    generation = "I'm sorry, I couldn't find a relevant answer to your question, even after rephrasing."
    return {**state, "generation": generation}

# --- 5. EDGE CONDITIONS ---
def decide_to_generate_or_rewrite(state: GraphState) -> str:
    console.print("[cyan]Step 3.5: Making a decision...[/cyan]")
    if state["rewrite_reason"] == "Relevant":
        return "generate"
    elif state.get("iterations", 0) >= 3:
        console.print("[bold red]Too many iterations. Exiting with 'cannot_answer'.[/bold red]")
        return "cannot_answer"
    else:
        return "rewrite"

# --- 6. GRAPH CONSTRUCTION ---
console.print("\n[bold green]Constructing the graph workflow...[/bold green]")
workflow = StateGraph(GraphState)

workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("rewrite", rewrite)
workflow.add_node("generate", generate)
workflow.add_node("cannot_answer", cannot_answer)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate_or_rewrite,
    {
        "generate": "generate",
        "rewrite": "rewrite",
        "cannot_answer": "cannot_answer"
    },
)
workflow.add_edge("rewrite", "retrieve")
workflow.add_edge("generate", END)
workflow.add_edge("cannot_answer", END)

app = workflow.compile()
console.print("[green]Graph compiled successfully.[/green]\n")

# --- 7. RUN QUERIES ---
questions = [
    "What are the four components of an agent system?",
    "How does self-reflection work in AI agents?",
    "What are the main challenges in building AI agents from a financial perspective?"
]

for i, q in enumerate(questions):
    console.print(Panel(f"[bold]Running Query #{i+1}:[/bold] \"{q}\"", title="Query Runner", border_style="blue"))
    initial_state = {"question": q, "iterations": 0}
    final_state = app.invoke(initial_state, {"recursion_limit": 10})
    console.print(Panel(final_state['generation'], title="[bold green]Final Answer[/bold green]", border_style="green", expand=True))
    console.print(f"[bold cyan]Completed in {final_state['iterations']} iterations[/bold cyan]")
    console.print("\n" + "="*80 + "\n")

console.print(Panel("[bold green]Adaptive RAG System Complete.[/bold green]", title="System Status", border_style="green"))

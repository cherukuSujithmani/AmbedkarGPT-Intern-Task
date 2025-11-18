"""
main.py - Simple RAG Q&A using LangChain + Chroma + Mistral (Ollama)
"""

import argparse
import os

from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


# CONFIG
SPEECH_FILE = "speech.txt"
PERSIST_DIR = "./chroma_db"
HUGGINGFACE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL = "mistral"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50

"""Load text content from file."""
def load_text(path: str) -> str:
    
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

"""Split text → embed → store to Chroma local directory."""
def build_vectorstore(text: str, persist_directory: str = PERSIST_DIR):
   
    print("[*] Splitting text into chunks...")
    splitter = CharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_text(text)
    docs = [Document(page_content=c) for c in chunks]

    print("[*] Loading HuggingFace embedding model...")
    embeddings = HuggingFaceEmbeddings(model_name=HUGGINGFACE_MODEL)

    print(f"[*] Building Chroma vectorstore at: {persist_directory}")
    vectordb = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=persist_directory,
    )

    print("[+] Vectorstore created successfully!")
    return vectordb

"""Load existing ChromaDB vectorstore."""
def load_vectorstore(persist_directory: str = PERSIST_DIR):
    print(f"[*] Loading existing ChromaDB from {persist_directory}...")
    embeddings = HuggingFaceEmbeddings(model_name=HUGGINGFACE_MODEL)
    vectordb = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )
    return vectordb

"""Format retrieved documents into a single string."""
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

"""Create a RAG chain using LCEL (LangChain Expression Language)."""
def create_rag_chain(vectordb: Chroma, ollama_model_name: str = OLLAMA_MODEL, k: int = 3):
    print(f"[*] Loading Ollama LLM model: {ollama_model_name}")
    llm = OllamaLLM(model=ollama_model_name)
    
    retriever = vectordb.as_retriever(search_kwargs={"k": k})
    
    # Create prompt template
    template = """You are an assistant answering questions based on the provided context from Dr. B.R. Ambedkar's speech.
Use only the information from the context below to answer the question. If you cannot answer based on the context, say so.

Context:
{context}

Question: {question}

Answer:"""
    
    prompt = ChatPromptTemplate.from_template(template)
    
    # Create RAG chain using LCEL
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain, retriever

"""Run interactive Q&A loop."""
def interactive_loop(rag_chain, retriever):
    print("\n=== Q&A Chat (type 'exit' to quit) ===\n")
    while True:
        question = input("You: ").strip()

        if question.lower() in {"exit", "quit"}:
            print("Bye!")
            break

        if not question:
            continue

        print("\n[*] Processing your question...")
        
        # Get answer
        answer = rag_chain.invoke(question)
        print("\nAnswer:\n", answer)
        
        # Show sources
        source_docs = retriever.invoke(question)
        print("\n--- Sources ---")
        for i, doc in enumerate(source_docs, 1):
            print(f"[{i}] {doc.page_content[:200]}...\n")


def main():
    parser = argparse.ArgumentParser(description="RAG Q&A System for Ambedkar's Speech")
    parser.add_argument("--build", action="store_true", help="Build/rebuild the vector database")
    args = parser.parse_args()

    # Check if speech file exists
    if not os.path.exists(SPEECH_FILE):
        print(f"Error: {SPEECH_FILE} not found!")
        print("Please create speech.txt with the provided text.")
        return

    # Build vectorstore mode
    if args.build:
        text = load_text(SPEECH_FILE)
        build_vectorstore(text)
        print("\n[+] Database built successfully!")
        print("Now run: python main.py")
        return

    # Normal Q&A mode - load existing DB
    if not os.path.exists(PERSIST_DIR):
        print("Error: Vectorstore missing!")
        print("Please run first: python main.py --build")
        return

    vectordb = load_vectorstore()
    rag_chain, retriever = create_rag_chain(vectordb)
    interactive_loop(rag_chain, retriever)


if __name__ == "__main__":
    main()
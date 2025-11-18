"""
AmbedkarGPT - Q&A System using RAG Pipeline
Assignment for Kalpit Pvt Ltd, UK - AI Intern Position

This script implements a Retrieval-Augmented Generation (RAG) system
that answers questions based on Dr. B.R. Ambedkar's speech text.

Components:
- Document Loading and Text Splitting
- Embeddings using HuggingFace
- Vector Storage with ChromaDB
- LLM using Ollama (Mistral 7B)
- RetrievalQA Chain for question answering
"""

import os
import sys
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama  # <-- FIXED IMPORT
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# Configuration
SPEECH_FILE = "speech.txt"
PERSIST_DIRECTORY = "./chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "mistral"


def check_speech_file():
    """
    Check if the speech.txt file exists in the current directory.
    Exit if not found.
    """
    if not os.path.exists(SPEECH_FILE):
        print(f"Error: {SPEECH_FILE} not found in the current directory.")
        print("Please ensure speech.txt exists before running this script.")
        sys.exit(1)
    print(f"✓ Found {SPEECH_FILE}")


def load_and_split_document():
    """
    Load the speech text file and split it into manageable chunks.

    Returns:
        list: List of document chunks ready for embedding
    """
    print("\n[1/5] Loading and splitting document...")

    # Load the text file
    loader = TextLoader(SPEECH_FILE, encoding="utf-8")
    documents = loader.load()
    print(f"✓ Loaded document with {len(documents[0].page_content)} characters")

    # Split text into chunks
    # chunk_size: number of characters per chunk
    # chunk_overlap: overlap between chunks to maintain context
    text_splitter = CharacterTextSplitter(
        chunk_size=500, chunk_overlap=50, separator="\n"
    )
    chunks = text_splitter.split_documents(documents)
    print(f"✓ Split into {len(chunks)} chunks")

    return chunks


def create_embeddings():
    """
    Initialize the HuggingFace embedding model.

    Returns:
        HuggingFaceEmbeddings: Embedding model instance
    """
    print("\n[2/5] Creating embeddings model...")

    # Initialize HuggingFace embeddings
    # This model converts text into vector representations
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},  # Use 'cuda' if GPU available
        encode_kwargs={"normalize_embeddings": True},
    )
    print(f"✓ Loaded embedding model: {EMBEDDING_MODEL}")

    return embeddings


def create_vector_store(chunks, embeddings):
    """
    Create or load a ChromaDB vector store with document embeddings.

    Args:
        chunks: List of document chunks
        embeddings: Embedding model instance

    Returns:
        Chroma: Vector store instance
    """
    print("\n[3/5] Creating vector store...")

    # Check if vector store already exists
    if os.path.exists(PERSIST_DIRECTORY):
        print("✓ Loading existing vector store...")
        vectorstore = Chroma(
            persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings
        )
    else:
        print("✓ Creating new vector store from documents...")
        # Create vector store from documents
        vectorstore = Chroma.from_documents(
            documents=chunks, embedding=embeddings, persist_directory=PERSIST_DIRECTORY
        )
        vectorstore.persist()
        print(f"✓ Vector store saved to {PERSIST_DIRECTORY}")

    return vectorstore


def initialize_llm():
    """
    Initialize the Ollama LLM (Mistral 7B).

    Returns:
        Ollama: LLM instance
    """
    print("\n[4/5] Initializing LLM...")

    try:
        # Initialize Ollama with Mistral model
        llm = Ollama(
            model=LLM_MODEL,
            temperature=0.2,  # Lower temperature for more focused answers
        )
        print(f"✓ Loaded Ollama model: {LLM_MODEL}")
        return llm
    except Exception as e:
        print(f"Error: Failed to initialize Ollama LLM.")
        print(f"Details: {e}")
        print("\nMake sure Ollama is running and Mistral model is installed:")
        print("  ollama serve")
        print("  ollama pull mistral")
        sys.exit(1)


def create_qa_chain(vectorstore, llm):
    """
    Create a RetrievalQA chain combining the vector store and LLM.

    Args:
        vectorstore: ChromaDB vector store
        llm: Ollama LLM instance

    Returns:
        RetrievalQA: Question-answering chain
    """
    print("\n[5/5] Creating QA chain...")

    # Create a custom prompt template
    prompt_template = """Use the following pieces of context to answer the question at the end. 
If you don't know the answer based on the context provided, just say that you don't know, don't try to make up an answer.
Keep the answer concise and relevant to the question.

Context: {context}

Question: {question}

Answer:"""

    PROMPT = PromptTemplate(
        template=prompt_template, input_variables=["context", "question"]
    )

    # Create retrieval QA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",  # "stuff" chains all retrieved docs into one prompt
        retriever=vectorstore.as_retriever(
            search_kwargs={"k": 3}  # Retrieve top 3 most relevant chunks
        ),
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT},
    )
    print("✓ QA chain created successfully")

    return qa_chain


def run_qa_system(qa_chain):
    """
    Run the interactive Q&A system in the command line.

    Args:
        qa_chain: RetrievalQA chain instance
    """
    print("\n" + "=" * 60)
    print("AmbedkarGPT - Q&A System Ready!")
    print("=" * 60)
    print("\nAsk questions about Dr. Ambedkar's speech.")
    print("Type 'quit', 'exit', or 'q' to end the session.\n")

    while True:
        # Get user question
        question = input("\nYour Question: ").strip()

        # Check for exit commands
        if question.lower() in ["quit", "exit", "q", ""]:
            print("\nThank you for using AmbedkarGPT. Goodbye!")
            break

        try:
            # Get answer from QA chain
            print("\nThinking...\n")
            result = qa_chain({"query": question})

            # Display answer
            print("-" * 60)
            print("Answer:")
            print(result["result"])
            print("-" * 60)

            # Optionally display source documents
            if result.get("source_documents"):
                print(
                    f"\n(Based on {len(result['source_documents'])} relevant text chunks)"
                )

        except Exception as e:
            print(f"\nError processing question: {e}")
            print("Please try again or check if Ollama is running.")


def main():
    """
    Main function to orchestrate the RAG pipeline setup and execution.
    """
    print("=" * 60)
    print("AmbedkarGPT - RAG-based Q&A System")
    print("Kalpit Pvt Ltd, UK - AI Intern Assignment")
    print("=" * 60)

    # Step 0: Check if speech file exists
    check_speech_file()

    # Step 1: Load and split document
    chunks = load_and_split_document()

    # Step 2: Create embeddings
    embeddings = create_embeddings()

    # Step 3: Create/load vector store
    vectorstore = create_vector_store(chunks, embeddings)

    # Step 4: Initialize LLM
    llm = initialize_llm()

    # Step 5: Create QA chain
    qa_chain = create_qa_chain(vectorstore, llm)

    # Step 6: Run interactive Q&A system
    run_qa_system(qa_chain)


if __name__ == "__main__":
    main()

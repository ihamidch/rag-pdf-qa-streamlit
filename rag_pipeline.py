"""
RAG Pipeline Fundamentals
--------------------------
Demonstrates the 5 core steps of Retrieval-Augmented Generation:

  1. Load documents
  2. Split text into chunks
  3. Convert chunks into embeddings
  4. Store embeddings in a vector database (FAISS)
  5. Retrieve relevant chunks for a query, then generate an answer

LLM: Groq (llama-3.3-70b-versatile)
Embeddings: free, local HuggingFace sentence-transformer (no OpenAI key needed)
"""

import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

DOCS_DIR = "docs"


def step1_load_documents():
    print("\nStep 1: Loading documents from 'docs/'...")
    loader = DirectoryLoader(DOCS_DIR, glob="**/*.txt", loader_cls=TextLoader)
    documents = loader.load()
    print(f"  Loaded {len(documents)} document(s).")
    return documents


def step2_split_text(documents):
    print("Step 2: Splitting text into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    print(f"  Created {len(chunks)} chunks.")
    return chunks


def step3_and_4_embed_and_store(chunks):
    print("Step 3: Converting chunks into embeddings...")
    print("  (using local HuggingFace model: sentence-transformers/all-MiniLM-L6-v2)")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    print("Step 4: Storing embeddings in FAISS vector database...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    print("  Vector store ready.")
    return vectorstore


def step5_retrieve_and_answer(vectorstore, query, llm):
    print(f"Step 5: Retrieving relevant chunks for query: '{query}'")
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    relevant_docs = retriever.invoke(query)

    print(f"  Retrieved {len(relevant_docs)} relevant chunk(s):")
    for i, doc in enumerate(relevant_docs, start=1):
        preview = doc.page_content[:80].replace("\n", " ")
        print(f"    [{i}] {preview}...")

    context = "\n\n".join(doc.page_content for doc in relevant_docs)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Answer the question using only the context below. "
                       "If the answer isn't in the context, say you don't know.\n\nContext:\n{context}"),
            ("human", "{question}"),
        ]
    )

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": query})
    return answer


def main():
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.3)

    documents = step1_load_documents()
    chunks = step2_split_text(documents)
    vectorstore = step3_and_4_embed_and_store(chunks)

    print("\nPipeline ready. Ask questions about the docs/ folder. Type 'exit' to quit.\n")

    while True:
        query = input("You: ").strip()
        if query.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if not query:
            continue

        answer = step5_retrieve_and_answer(vectorstore, query, llm)
        print(f"\nAnswer: {answer}\n")


if __name__ == "__main__":
    main()

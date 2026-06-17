"""
Streamlit frontend for the RAG Pipeline Fundamentals project.

Run with: streamlit run streamlit_app.py
"""

import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

DOCS_DIR = "docs"

st.set_page_config(page_title="RAG Pipeline Demo", page_icon="🔎")
st.title("🔎 RAG Pipeline Fundamentals")
st.caption("Load → Split → Embed → Store → Retrieve, powered by Groq + FAISS")


@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


@st.cache_resource(show_spinner=False)
def get_llm():
    return ChatGroq(model="llama-3.3-70b-versatile", temperature=0.3)


@st.cache_resource(show_spinner=False)
def build_sample_vectorstore():
    loader = DirectoryLoader(DOCS_DIR, glob="**/*.txt", loader_cls=TextLoader)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    vectorstore = FAISS.from_documents(chunks, get_embeddings())
    return vectorstore, len(documents), len(chunks)


def build_vectorstore_from_pdfs(uploaded_files):
    documents = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for uploaded_file in uploaded_files:
            tmp_path = os.path.join(tmp_dir, uploaded_file.name)
            with open(tmp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            loader = PyPDFLoader(tmp_path)
            documents.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    vectorstore = FAISS.from_documents(chunks, get_embeddings())
    return vectorstore, len(documents), len(chunks)


if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY not found. Add it to your .env file and restart the app.")
    st.stop()

llm = get_llm()

# ---- Source selection ----
st.sidebar.header("Document source")
source = st.sidebar.radio("Choose a source:", ["Sample docs (docs/ folder)", "Upload your own PDF(s)"])

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
    st.session_state.source_label = None

if source == "Sample docs (docs/ folder)":
    if st.session_state.source_label != "sample":
        with st.spinner("Loading sample documents and building the vector index..."):
            vectorstore, num_docs, num_chunks = build_sample_vectorstore()
            st.session_state.vectorstore = vectorstore
            st.session_state.source_label = "sample"
        st.success(f"Indexed {num_docs} document(s) into {num_chunks} chunks.")
    else:
        st.info("Using sample docs (already indexed).")

else:
    uploaded_files = st.sidebar.file_uploader(
        "Upload one or more PDF files", type=["pdf"], accept_multiple_files=True
    )
    process = st.sidebar.button("Process PDF(s)", disabled=not uploaded_files)

    if process and uploaded_files:
        with st.spinner("Loading PDF(s), splitting, embedding, and indexing..."):
            vectorstore, num_docs, num_chunks = build_vectorstore_from_pdfs(uploaded_files)
            st.session_state.vectorstore = vectorstore
            st.session_state.source_label = "pdf"
        st.success(f"Indexed {num_docs} page(s) into {num_chunks} chunks from {len(uploaded_files)} PDF(s).")

    if st.session_state.vectorstore is None or st.session_state.source_label != "pdf":
        if st.session_state.source_label != "pdf":
            st.info("Upload PDF(s) and click 'Process PDF(s)' in the sidebar to begin.")

# ---- Q&A ----
if st.session_state.vectorstore is not None:
    query = st.text_input("Ask a question about the indexed document(s):")

    if query:
        retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3})

        with st.spinner("Retrieving relevant chunks..."):
            relevant_docs = retriever.invoke(query)
            context = "\n\n".join(doc.page_content for doc in relevant_docs)

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Answer the question using only the context below. "
                    "If the answer isn't in the context, say you don't know.\n\nContext:\n{context}",
                ),
                ("human", "{question}"),
            ]
        )
        chain = prompt | llm | StrOutputParser()

        with st.spinner("Generating answer..."):
            answer = chain.invoke({"context": context, "question": query})

        st.markdown("### Answer")
        st.write(answer)

        with st.expander("Show retrieved chunks (the RAG context)"):
            for i, doc in enumerate(relevant_docs, start=1):
                source_info = doc.metadata.get("source", "")
                page_info = doc.metadata.get("page")
                label = f"**Chunk {i}**"
                if page_info is not None:
                    label += f" (page {page_info + 1})"
                st.markdown(label)
                st.write(doc.page_content)
                st.divider()

# RAG Pipeline Fundamentals

A minimal, clearly-commented implementation of the 5 core steps of Retrieval-Augmented Generation (RAG):

1. **Load documents** — read `.txt` files from `docs/`.
2. **Split text into chunks** — break documents into overlapping chunks with `RecursiveCharacterTextSplitter`.
3. **Convert chunks into embeddings** — turn each chunk into a vector using a free, local HuggingFace sentence-transformer model.
4. **Store in a vector database** — embeddings are stored in FAISS for fast similarity search.
5. **Retrieve relevant chunks** — for a given question, the most similar chunks are retrieved and passed to an LLM (Groq's Llama 3.3 70B) to generate a grounded answer.

This is the foundational pipeline behind RAG systems, written step-by-step with print statements so each stage is visible when running it.

## Setup

```bash
python -m venv venv
venv\Scripts\Activate.ps1      # Windows PowerShell
# source venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
```

Create a `.env` file (or copy `.env.example`) and add a free Groq API key (get one at https://console.groq.com):

```
GROQ_API_KEY=your_key_here
```

## Run (terminal version)

```bash
python rag_pipeline.py
```

## Run (Streamlit web UI)

```bash
streamlit run streamlit_app.py
```

This opens a browser tab where you can either use the built-in sample docs or upload your own PDF(s) from the sidebar. It shows the generated answer plus an expandable section with the actual retrieved chunks used as context — great for demoing visually in a video.

Example:

```
You: What is the difference between Continuous Deployment and Continuous Delivery?
Step 5: Retrieving relevant chunks for query: '...'
  Retrieved 3 relevant chunk(s):
    [1] Continuous Deployment (CD) extends this by automatically...
    ...
Answer: Continuous Delivery keeps code always deployable but requires...
```

## Stack

- LangChain (document loading, text splitting, prompt templates, output parsing)
- HuggingFace `sentence-transformers/all-MiniLM-L6-v2` for embeddings (free, local)
- FAISS for vector storage and similarity search
- Groq (`llama-3.3-70b-versatile`) for answer generation

## Push to GitHub

```bash
git init
git add .
git commit -m "RAG pipeline fundamentals: load, split, embed, store, retrieve"
git branch -M main
git remote add origin <your-new-repo-url>.git
git push -u origin main
```

# RAG-Based ChatBot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions **strictly from your own documents**. It ingests PDFs into a persistent [Chroma](https://www.trychroma.com/) vector store using local [HuggingFace](https://huggingface.co/) sentence-transformer embeddings, retrieves the most relevant context with MMR + multi-query retrieval, and generates grounded answers with [Mistral AI](https://mistral.ai/).

Available both as a command-line chatbot and as a [Streamlit](https://streamlit.io/) web app.

---

## Features

- **Document ingestion** — load a PDF, split it into chunks, and persist embeddings to a local Chroma database.
- **Grounded answers** — the model is instructed to answer only from retrieved context, not from its own knowledge.
- **Smart retrieval** — combines Maximal Marginal Relevance (MMR) search with a Multi-Query Retriever to improve recall and reduce redundancy.
- **Local embeddings** — uses `sentence-transformers/all-MiniLM-L6-v2`, so embedding runs on your machine (no embedding API costs).
- **Two interfaces** — a terminal chatbot and a Streamlit UI with in-browser PDF upload.

---

## Tech Stack

| Component        | Technology                                        |
| ---------------- | ------------------------------------------------- |
| LLM              | Mistral AI (`mistral-small-2506`)                 |
| Embeddings       | HuggingFace `all-MiniLM-L6-v2` (local)            |
| Vector store     | Chroma (persisted to `chroma_db/`)                |
| Orchestration    | LangChain                                         |
| Web UI           | Streamlit                                         |

---

## Project Structure

```
rag/
├── database_ingestion.py   # Ingest a PDF into the Chroma vector store
├── rag2.py                 # Command-line RAG chatbot
├── rag2ui.py               # Streamlit web app (chat + PDF upload)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Prerequisites

- Python 3.10+
- A [Mistral AI API key](https://console.mistral.ai/)

---

## Setup

1. **Clone the repository**

   ```bash
   git clone https://github.com/soumyanayak123456789-creator/RAG-Based-Chatbot.git
   cd RAG-Based-Chatbot
   ```

2. **Create and activate a virtual environment**

   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your API key**

   Create a `.env` file in the project root:

   ```env
   MISTRAL_API_KEY=your_mistral_api_key_here
   ```

---

## Usage

### 1. Ingest a document

Point `database_ingestion.py` at your PDF (update the file path near the top of the script), then run it to build the vector store:

```bash
python database_ingestion.py
```

This creates a persistent `chroma_db/` directory with your document embeddings.

### 2. Chat from the terminal

```bash
python rag2.py
```

Type your questions at the `You:` prompt. Type `exit` to quit.

### 3. Run the web app

```bash
streamlit run rag2ui.py
```

The Streamlit UI lets you chat with your documents and upload additional PDFs to append to the database directly from the browser.

---

## How It Works

1. **Ingestion** — the PDF is loaded (`PyPDFLoader`) and split into 1000-character chunks with 50-character overlap (`RecursiveCharacterTextSplitter`).
2. **Embedding** — each chunk is embedded locally with `all-MiniLM-L6-v2` and stored in Chroma.
3. **Retrieval** — at query time, an MMR retriever fetches diverse, relevant chunks, and a Multi-Query Retriever reformulates the question to broaden recall.
4. **Generation** — retrieved context is injected into a prompt that constrains the Mistral model to answer only from that context.

---

## Notes

- The first run downloads the HuggingFace embedding model (a few hundred MB) and caches it locally.
- The `chroma_db/` directory is generated locally and is intentionally excluded from version control; regenerate it by running `database_ingestion.py`.
- Never commit your `.env` file or API keys.

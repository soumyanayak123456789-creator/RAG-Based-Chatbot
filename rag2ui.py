import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="◈",
    layout="centered"
)

# ── Safe minimal CSS — does NOT hide header or sidebar toggle ──────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400&display=swap');

.stApp {
    background-color: #111111;
    font-family: 'IBM Plex Mono', monospace;
}

section[data-testid="stSidebar"] {
    background-color: #161616;
    border-right: 1px solid #2a2a2a;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 4rem;
}

/* Only hide the streamlit footer watermark, keep header intact */
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Cached resources ───────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading embedding model...")
def load_embed_model():
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


@st.cache_resource(show_spinner="Connecting to vector store...")
def load_vector_store(_embed_model):
    from langchain_community.vectorstores import Chroma
    return Chroma(
        embedding_function=_embed_model,
        persist_directory="chroma_db"
    )


@st.cache_resource(show_spinner="Loading LLM...")
def load_llm():
    from langchain_mistralai import ChatMistralAI
    return ChatMistralAI(model_name="mistral-small-2506")


@st.cache_resource
def load_prompt():
    from langchain_core.prompts import ChatPromptTemplate
    return ChatPromptTemplate.from_messages([
        ("system", "You are an AI that answers questions strictly from the provided context. Do not use your own knowledge."),
        ("human", "Context:\n{context}\n\nQuestion: {query}")
    ])


# ── Session state ──────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("**◈ RAG Chatbot**")
    st.divider()

    st.caption("ADD PDF TO DATABASE")
    uploaded_file = st.file_uploader(
        label="Upload PDF",
        type=["pdf"],
        label_visibility="collapsed"
    )

    if uploaded_file is not None:
        if st.button("Append to Database", use_container_width=True):
            with st.spinner("Processing PDF..."):
                try:
                    from langchain_community.document_loaders import PyPDFLoader
                    from langchain_text_splitters import RecursiveCharacterTextSplitter

                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name

                    loader   = PyPDFLoader(tmp_path)
                    docs     = loader.load()
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=50
                    )
                    chunks = splitter.split_documents(docs)

                    embed_model  = load_embed_model()
                    vector_store = load_vector_store(embed_model)
                    vector_store.add_documents(chunks)

                    os.unlink(tmp_path)
                    st.success(f"Added {len(chunks)} chunks from {uploaded_file.name}")

                except Exception as e:
                    st.error(f"Failed: {e}")

    st.divider()

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption(f"{len(st.session_state.messages)} messages in session")


# ── Main chat area ─────────────────────────────────────────────────────────────

st.markdown("### ◈ RAG Chatbot")
st.caption("Answers strictly from your uploaded documents.")
st.divider()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

query = st.chat_input("Ask something about your documents...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving context..."):
            try:
                from langchain_classic.retrievers.multi_query import MultiQueryRetriever

                embed_model  = load_embed_model()
                vector_store = load_vector_store(embed_model)
                llm          = load_llm()
                prompt       = load_prompt()

                mmr_retriever = vector_store.as_retriever(
                    search_type="mmr",
                    search_kwargs={
                        "k": 3,
                        "fetch_k": 10,
                        "lambda_mult": 0.5
                    }
                )

                multi_query_retriever = MultiQueryRetriever.from_llm(
                    retriever=mmr_retriever,
                    llm=llm
                )

                results      = multi_query_retriever.invoke(query)
                context      = "\n\n".join([r.page_content for r in results])
                final_prompt = prompt.invoke({"query": query, "context": context})
                response     = llm.invoke(final_prompt)

                st.write(response.content)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response.content
                })

            except Exception as e:
                st.error(f"Error: {e}")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"Error: {e}"
                })
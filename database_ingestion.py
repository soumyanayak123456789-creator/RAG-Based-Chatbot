from dotenv import load_dotenv
load_dotenv()
from langchain_community.document_loaders import PyPDFLoader
data= PyPDFLoader("deeplearning.pdf")
from langchain_huggingface import HuggingFaceEmbeddings
embed_model=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
splitter=RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=50
)
docs=data.load()
chunks=splitter.split_documents(docs)
from langchain_community.vectorstores import Chroma
vector_store=Chroma.from_documents(
    documents=chunks,
    embedding=embed_model,
    persist_directory="chroma_db"
)


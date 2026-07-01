from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI
model=ChatMistralAI(model_name="mistral-small-2506")
from langchain_core.prompts import ChatPromptTemplate
prompt=ChatPromptTemplate.from_messages([
    ("system","You are an ai that answers the question provided to you from the context that is provided to you too and not use any data of your own knowledge"),
    ("human","this will contain the context required to answer the query {query} and the context is {context}")
])
from langchain_huggingface import HuggingFaceEmbeddings
embed_model=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
from langchain_community.vectorstores import Chroma
vector_stores=Chroma(
    embedding_function=embed_model,
    persist_directory="chroma_db"
)
mmr_retriever=vector_stores.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":3,
        "fetch_k":10,
        "lambda_mult":0.5
    }
)
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
multi_query_retriever=MultiQueryRetriever.from_llm(
    retriever=mmr_retriever,
    llm=model
)
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
print("--------------------------------Welcome to GenAI RAG Based ChatBot-------------------------")
print("--------------------------------type 'exit' to exit------------------------------")
while True:
    query=input("You: ")
    if query.lower()=="exit":
        break
    queries=multi_query_retriever.invoke(query)
    context="\n".join([q.page_content for q in queries])
    final_prompt=prompt.invoke({
        "query":query,
        "context":context})
    response=model.invoke(final_prompt)
    print(f"Bot: {response.content}")
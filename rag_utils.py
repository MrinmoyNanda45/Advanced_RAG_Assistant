import os
import json
import streamlit as st
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import (
    PyPDFLoader,
    CSVLoader,
    TextLoader
)

from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_core.prompts import ChatPromptTemplate

from langchain.chains.combine_documents import (
    create_stuff_documents_chain
)

from langchain.chains import create_retrieval_chain

from langchain_huggingface import HuggingFaceEmbeddings


load_dotenv()

VECTOR_DB_PATH = "vector_store"

HISTORY_DIR = "chat_history"
HISTORY_FILE = os.path.join(HISTORY_DIR, "history.json")

os.makedirs(VECTOR_DB_PATH, exist_ok=True)
os.makedirs(HISTORY_DIR, exist_ok=True)


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def process_files(files,
                  chunk_size=1000,
                  chunk_overlap=200):

    docs = []

    for file in files:

        extension = os.path.splitext(file.name)[-1].lower()

        temp_path = f"temp_{file.name}"

        with open(temp_path, "wb") as f:
            f.write(file.read())

        if extension == ".pdf":
            loader = PyPDFLoader(temp_path)

        elif extension == ".csv":
            loader = CSVLoader(temp_path)

        elif extension == ".txt":
            loader = TextLoader(temp_path)

        else:
            continue

        loaded_docs = loader.load()

        for doc in loaded_docs:
            doc.metadata["source_file"] = file.name

        docs.extend(loaded_docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = splitter.split_documents(docs)

    embeddings = get_embeddings()

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTOR_DB_PATH
    )

    return len(chunks)


def ask_question(query, top_k=5):

    if not os.path.exists(VECTOR_DB_PATH):
        return (
            "Please upload and process documents first.",
            [],
            0
        )

    vectordb = Chroma(
        persist_directory=VECTOR_DB_PATH,
        embedding_function=get_embeddings()
    )

    retriever = vectordb.as_retriever(
        search_kwargs={"k": top_k}
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template(
        """
You are a professional RAG assistant.

Use only the provided context.

If the answer is unavailable in the context,
say:

"I couldn't find that information in the uploaded documents."

Context:
{context}

Question:
{input}
"""
    )

    document_chain = create_stuff_documents_chain(
        llm,
        prompt
    )

    retrieval_chain = create_retrieval_chain(
        retriever,
        document_chain
    )

    response = retrieval_chain.invoke(
        {"input": query}
    )

    answer = response["answer"]

    context_docs = response["context"]

    sources = []

    for doc in context_docs:

        sources.append({
            "file": doc.metadata.get(
                "source_file",
                "Unknown"
            ),
            "page": doc.metadata.get(
                "page",
                "N/A"
            )
        })

    log_conversation(
        query,
        answer,
        sources
    )

    return answer, sources, len(context_docs)


def log_conversation(
        query,
        answer,
        sources):

    entry = {
        "query": query,
        "answer": answer,
        "sources": sources
    }

    history = []

    if os.path.exists(HISTORY_FILE):

        with open(
            HISTORY_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            try:
                history = json.load(f)
            except:
                history = []

    history.append(entry)

    with open(
        HISTORY_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            history,
            f,
            indent=4,
            ensure_ascii=False
        )


def load_conversation_history():

    if os.path.exists(HISTORY_FILE):

        with open(
            HISTORY_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            return json.load(f)

    return []

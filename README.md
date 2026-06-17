# 📄 Advanced RAG Assistant

An Advanced Retrieval-Augmented Generation (RAG) application that enables users to chat with PDF, CSV, and TXT documents using Gemini 2.5 Flash, ChromaDB, LangChain, and Hugging Face Embeddings.

## 🚀 Live Demo

Add your deployed Hugging Face Space link here:

```text
https://your-space-name.hf.space
```

---

## 📌 Overview

Advanced RAG Assistant allows users to upload documents and ask natural language questions about their content. The application retrieves the most relevant document chunks using semantic search and generates accurate, source-aware responses using Google's Gemini model.

This project demonstrates modern Generative AI workflows including document ingestion, vector embeddings, retrieval, prompt engineering, and conversational AI.

---

## ✨ Features

* 📂 Upload PDF, CSV, and TXT documents
* 🔍 Semantic document search using vector embeddings
* 🤖 Gemini 2.5 Flash powered responses
* 📚 Source-aware answers with page references
* ⚙️ Adjustable Chunk Size and Chunk Overlap
* 🎯 Configurable Top-K Retrieval
* 💬 Interactive Streamlit Chat Interface
* 📊 Retrieval Statistics and Response Metrics
* 📝 Conversation History Tracking
* 🚀 Deployable on Hugging Face Spaces

---

## 🏗️ Architecture

```text
User Query
     │
     ▼
Retriever (ChromaDB)
     │
     ▼
Relevant Chunks
     │
     ▼
Gemini 2.5 Flash
     │
     ▼
Source-Aware Response
```

---

## 🛠️ Tech Stack

### LLM

* Gemini 2.5 Flash

### Framework

* LangChain

### Vector Database

* ChromaDB

### Embeddings

* BAAI/bge-small-en-v1.5

### Frontend

* Streamlit

### Language

* Python

---

## 📂 Project Structure

```text
Advanced_RAG/
│
├── app.py
├── rag_utils.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── vector_store/
└── chat_history/
```

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/your-username/Advanced-RAG-Assistant.git

cd Advanced-RAG-Assistant
```

### Create Virtual Environment

```bash
python -m venv .venv
```

### Activate Environment

Windows:

```bash
.venv\Scripts\activate
```

Linux/Mac:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Environment Variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=YOUR_GOOGLE_API_KEY
```

---

## ▶️ Run Application

```bash
streamlit run app.py
```

---

## 📊 Retrieval Parameters

| Parameter       | Description                                         |
| --------------- | --------------------------------------------------- |
| Chunk Size      | Size of each text chunk stored in vector database   |
| Chunk Overlap   | Overlapping text between chunks to preserve context |
| Top-K Retrieval | Number of relevant chunks retrieved per query       |

### Recommended Values

```text
Chunk Size      : 800 - 1200
Chunk Overlap   : 100 - 200
Top-K Retrieval : 3 - 5
```

---

## 🎯 Sample Workflow

1. Upload one or more documents.
2. Process documents into embeddings.
3. Ask questions in natural language.
4. Retrieve relevant chunks.
5. Generate source-grounded answers.
6. Display citations and retrieval statistics.

---

## 📸 Screenshots

Add screenshots here after deployment.

### Home Page

```text
Insert Screenshot
```

### Chat Interface

```text
Insert Screenshot
```

### Retrieval Results

```text
Insert Screenshot
```

---

## 🔮 Future Enhancements

* Hybrid Search (BM25 + Vector Search)
* Re-ranking Pipeline
* Conversational Memory
* Streaming LLM Responses
* RAG Evaluation Dashboard (RAGAS)
* Multi-user Authentication
* PDF Highlighting & Citations
* Knowledge Graph Integration

---

## 💼 Skills Demonstrated

* Generative AI
* Retrieval-Augmented Generation (RAG)
* Prompt Engineering
* Vector Databases
* Semantic Search
* LangChain
* LLM Application Development
* Streamlit Deployment
* Hugging Face Spaces
* Python

---

## 🤝 Connect With Me

LinkedIn:

```text
https://linkedin.com/in/your-profile
```

GitHub:

```text
https://github.com/your-username
```

---

## ⭐ If you found this project useful, consider giving it a star.

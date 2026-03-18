# PolicyGPT – AI Company Policy Assistant

PolicyGPT is a Retrieval Augmented Generation (RAG) based AI assistant that answers company policy questions using PDF documents. It uses FastAPI, LangChain, ChromaDB, and a React ChatGPT-style UI.

---

# Features

• AI powered company policy assistant  
• RAG architecture (PDF → Embeddings → Vector DB → LLM)  
• FastAPI backend  
• React ChatGPT style frontend  
• Streaming AI responses (typing effect)  
• Role based access control (Employee / Management)  
• Vector search using ChromaDB  
• Policy document ingestion from PDFs  
• Source document tracking  
• Clean dark UI interface  

---

# Architecture

User Question  
↓  
React Frontend  
↓  
FastAPI Backend  
↓  
LangChain Retriever  
↓  
Chroma Vector Database  
↓  
Policy Documents (PDF)  
↓  
LLM (Llama-3 via OpenRouter)  
↓  
Streaming Response → UI  

---

# Screenshots

## Chat Interface

(Add screenshot here)

Example:

![UI Screenshot](docs/ui.png)

---

# Tech Stack

## Frontend
• React  
• CSS  
• Fetch Streaming API  

## Backend
• FastAPI  
• LangChain  
• OpenRouter LLM  
• ChromaDB  
• Sentence Transformers  

## AI Components

• RAG Pipeline  
• Embeddings Model  
• Vector Search  
• Prompt Engineering  

---

# Installation

## Backend Setup

Install dependencies:

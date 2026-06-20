# 📋 Meeting Notes Summariser

An AI-powered meeting intelligence system that transforms messy transcripts 
into structured summaries and allows semantic Q&A over meeting content.

## Features
- 📝 Paste text or upload `.txt` / `.pdf` transcripts
- ✅ Extracts key decisions, action items, and unresolved issues
- 💬 Ask natural language questions about any meeting (RAG-powered)
- 🧠 Structured output via Pydantic schemas

## Tech Stack
- **LLM:** Google Gemini 2.5 Flash
- **RAG:** LangChain + ChromaDB + HuggingFace Embeddings (all-MiniLM-L6-v2)
- **Structured Output:** Pydantic
- **UI:** Streamlit
- **File Support:** PDF (PyPDF2) + TXT

## Setup

1. Clone the repo
2. Install dependencies:
   pip install -r requirements.txt
3. Create a `.env` file:
   GEMINI_API_KEY=your_key_here
4. Run:
   streamlit run streamlit_app.py

## Architecture

User uploads transcript
       ↓
Gemini 2.5 Flash → Structured JSON summary (Pydantic validated)
       ↓
LangChain splits transcript into chunks
       ↓
HuggingFace embeds chunks → ChromaDB vector store
       ↓
User asks question → semantic search → Gemini answers from context
import streamlit as st
from google import genai
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Optional
import os, json
import PyPDF2
import io

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY)

# --- Pydantic Schema ---
class ActionItem(BaseModel):
    owner: str
    task: str
    deadline: Optional[str] = "Not specified"

class MeetingSummary(BaseModel):
    summary: str
    decisions: list[str]
    action_items: list[ActionItem]
    unresolved: list[str]

# --- File Reader ---
def read_pdf(file_bytes) -> str:
    reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
    return "".join(page.extract_text() for page in reader.pages)

# --- Summariser ---
def summarise(transcript: str) -> MeetingSummary:
    prompt = f"""
You are an expert meeting assistant. Analyse this meeting transcript and extract structured information.

Transcript:
{transcript}

Respond ONLY with a valid JSON object matching this exact structure:
{{
    "summary": "2-3 line summary here",
    "decisions": ["decision 1", "decision 2"],
    "action_items": [
        {{"owner": "Person Name", "task": "what they need to do", "deadline": "by when or null"}}
    ],
    "unresolved": ["thing discussed but not decided"]
}}

No extra text, no markdown, just the JSON object.
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    raw = response.text.strip().removeprefix("```json").removesuffix("```").strip()
    data = json.loads(raw)
    return MeetingSummary(**data)

# --- RAG: Build Vector Store from transcript ---
@st.cache_resource
def build_vectorstore(transcript: str):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=200
    )
    chunks = splitter.split_text(transcript)
    docs = [Document(page_content=chunk) for chunk in chunks]

    # Local embeddings — no API needed
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    vectorstore = Chroma.from_documents(docs, embeddings)
    return vectorstore

# --- RAG: Answer a question ---
def ask_question(vectorstore, question: str) -> str:
    # Step 3: Find relevant chunks
    relevant_docs = vectorstore.similarity_search(question, k=5)
    context = "\n\n".join([doc.page_content for doc in relevant_docs])

    # Step 4: Send question + context to Gemini
    prompt = f"""
You are a helpful meeting assistant. Answer the question based ONLY on the meeting transcript excerpts below.
If the answer is not in the excerpts, say "I couldn't find that in the transcript."

Transcript excerpts:
{context}

Question: {question}

Answer clearly and concisely.
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text

# --- Streamlit UI ---
st.set_page_config(page_title="Meeting Notes Summariser", page_icon="📋", layout="wide")

st.title("📋 Meeting Notes Summariser")
st.markdown("Paste a messy meeting transcript or upload a file — get a clean summary and ask questions about it.")

st.divider()

# Input method
input_method = st.radio("Choose input method:", ["📝 Paste Text", "📂 Upload File"], horizontal=True)
transcript = ""

if input_method == "📝 Paste Text":
    transcript = st.text_area(
        "Paste your meeting transcript here:",
        height=250,
        placeholder="ok so john said we need to finalize the landing page by friday..."
    )
else:
    uploaded_file = st.file_uploader("Upload transcript (.txt or .pdf)", type=["txt", "pdf"])
    if uploaded_file:
        if uploaded_file.name.endswith(".pdf"):
            transcript = read_pdf(uploaded_file.read())
        else:
            transcript = uploaded_file.read().decode("utf-8")
        st.success(f"✅ File loaded: {uploaded_file.name} ({len(transcript)} characters)")
        with st.expander("Preview transcript"):
            st.text(transcript[:1000] + "..." if len(transcript) > 1000 else transcript)

# Summarise button
if st.button("✨ Summarise", type="primary", disabled=not transcript.strip()):
    with st.spinner("Analysing transcript..."):
        try:
            meeting = summarise(transcript)
            st.session_state["meeting"] = meeting
            st.session_state["transcript"] = transcript
            st.session_state["chat_history"] = []
        except Exception as e:
            st.error(f"Something went wrong: {e}")

# --- Display Summary ---
if "meeting" in st.session_state:
    meeting = st.session_state["meeting"]

    st.divider()
    st.subheader("📋 Summary")
    st.info(meeting.summary)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("✅ Key Decisions")
        if meeting.decisions:
            for d in meeting.decisions:
                st.markdown(f"• {d}")
        else:
            st.markdown("_No decisions recorded_")

    with col2:
        st.subheader("❓ Unresolved Items")
        if meeting.unresolved:
            for u in meeting.unresolved:
                st.markdown(f"• {u}")
        else:
            st.markdown("_Nothing unresolved_ 🎉")

    st.subheader("📌 Action Items")
    if meeting.action_items:
        for item in meeting.action_items:
            with st.container(border=True):
                col_a, col_b, col_c = st.columns([2, 4, 2])
                col_a.markdown(f"**👤 {item.owner}**")
                col_b.markdown(item.task)
                col_c.markdown(f"🗓️ {item.deadline or 'Not specified'}")
    else:
        st.markdown("_No action items identified_")

    # --- RAG Q&A Section ---
    st.divider()
    st.subheader("💬 Ask Questions About This Meeting")
    st.markdown("_Powered by RAG — searches the transcript semantically_")

    # Build vectorstore once per transcript
    with st.spinner("Building search index..."):
        vectorstore = build_vectorstore(st.session_state["transcript"])

    # Chat history display
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Question input
    question = st.chat_input("Ask anything about the meeting...")
    if question:
        st.session_state["chat_history"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching transcript..."):
                answer = ask_question(vectorstore, question)
            st.markdown(answer)
            st.session_state["chat_history"].append({"role": "assistant", "content": answer})
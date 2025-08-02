import streamlit as st
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline

# ✅ Page config — must be FIRST Streamlit command
st.set_page_config(page_title="StudyMate PDF QA", layout="centered")

# ✅ Inject custom CSS
st.markdown("""
    <style>
    /* Hide Streamlit default header and footer */
    #MainMenu, footer, header {visibility: hidden;}

    /* Center content */
    .block-container {
        padding-top: 2rem;
        max-width: 900px;
        margin: auto;
    }

    /* Title style */
    h1 {
        color: #2c3e50;
        text-align: center;
    }

    /* File uploader & input box */
    .stTextInput > div > div > input {
        background-color: #f5f5f5;
        color: #333;
        padding: 12px;
        border-radius: 8px;
        border: 1px solid #ccc;
    }

    /* Styled answer box */
    .answer-box {
        background-color: #e6f7ff;
        padding: 16px;
        border-radius: 10px;
        border-left: 6px solid #1890ff;
        margin-top: 15px;
        font-size: 18px;
        color: #333;
    }

    .stSpinner > div > div {
        color: #1890ff !important;
    }

    </style>
""", unsafe_allow_html=True)

# App title
st.title("📘 StudyMate PDF Question Answering")

# Sidebar file upload
st.sidebar.header("Upload your PDF")
uploaded_file = st.sidebar.file_uploader("Choose a PDF file", type="pdf")

# Load models with caching
@st.cache_resource
def load_models():
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    qa_pipeline = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")
    return embedder, qa_pipeline

embedder, qa_pipeline = load_models()

# PDF text extraction
def extract_text(pdf_file):
    text = ""
    with fitz.open(stream=pdf_file.read(), filetype="pdf") as doc:
        for page in doc:
            text += page.get_text()
    return text

# Chunking
def split_text(text, chunk_size=400):
    sentences = text.split(". ")
    chunks = []
    current_chunk = ""

    for sentence in sentences:
        if len(current_chunk) + len(sentence) < chunk_size:
            current_chunk += sentence + ". "
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sentence + ". "
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks

# FAISS index
def create_index(chunks, embedder):
    embeddings = embedder.encode(chunks)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    return index, embeddings

# Main interaction
if uploaded_file:
    with st.spinner("🔍 Extracting and indexing PDF..."):
        text = extract_text(uploaded_file)
        chunks = split_text(text)
        index, embeddings = create_index(chunks, embedder)

    question = st.text_input("💬 Ask a question from the PDF:")

    if question:
        with st.spinner("🧠 Generating answer..."):
            question_embedding = embedder.encode([question])
            D, I = index.search(np.array(question_embedding), k=3)
            top_chunks = [chunks[i] for i in I[0]]
            context = " ".join(top_chunks)

            result = qa_pipeline({
                "context": context,
                "question": question
            })

            # Styled answer display
            st.markdown(f"<div class='answer-box'>🔎 <b>Answer:</b><br>{result['answer']}</div>", unsafe_allow_html=True)

            with st.expander("📄 View context used for this answer"):
                st.write(context)
else:
    st.info("📎 Please upload a PDF file to begin.")
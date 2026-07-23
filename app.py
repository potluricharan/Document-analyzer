import streamlit as st
import os
import shutil
import pickle
from src.data_loader import load_all_documents
from src.vector_store import FaissVectorStore
from src.search import RAGSearch

st.set_page_config(page_title="Multi-Format RAG Framework", page_icon="🗂️", layout="wide")
st.title("🗂️ Unified Document Knowledge Base (FAISS + Groq)")

DATA_DIR = "./data"
STORE_DIR = "./faiss_store"
IMAGE_DIR = "./extracted_images"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(STORE_DIR, exist_ok=True)
os.makedirs(IMAGE_DIR, exist_ok=True)

def get_vector_count():
    meta_path = os.path.join(STORE_DIR, "metadata.pkl")
    faiss_path = os.path.join(STORE_DIR, "faiss.index")
    if os.path.exists(meta_path) and os.path.exists(faiss_path):
        try:
            with open(meta_path, "rb") as f:
                return len(pickle.load(f))
        except Exception:
            return 0
    return 0

st.sidebar.header("📁 Document Ingestion Context")
uploaded_files = st.sidebar.file_uploader(
    "Upload raw data tracks (PDF, TXT, CSV, XLSX, DOCX, JSON)", 
    type=["pdf", "txt", "csv", "xlsx", "docx", "json"], 
    accept_multiple_files=True
)

if uploaded_files:
    existing_files = os.listdir(DATA_DIR)
    uploaded_names = [f.name for f in uploaded_files]
    
    if sorted(existing_files) != sorted(uploaded_names):
        # Deep clean directory tracks safely
        for file in existing_files:
            target = os.path.join(DATA_DIR, file)
            if os.path.isfile(target):
                os.remove(target)
            elif os.path.isdir(target):
                shutil.rmtree(target)
                
        if os.path.exists(IMAGE_DIR):
            shutil.rmtree(IMAGE_DIR)
        os.makedirs(IMAGE_DIR, exist_ok=True)
                
        for up_file in uploaded_files:
            with open(os.path.join(DATA_DIR, up_file.name), "wb") as buffer:
                buffer.write(up_file.getbuffer())
        st.sidebar.success(f"💾 Staged {len(uploaded_files)} files!")

if st.sidebar.button("Rebuild Vector Indexes ⚡"):
    if uploaded_files:
        with st.spinner("Rebuilding indexes..."):
            try:
                if os.path.exists(STORE_DIR):
                    shutil.rmtree(STORE_DIR)
                os.makedirs(STORE_DIR, exist_ok=True)
                
                loaded_docs = load_all_documents(DATA_DIR)
                if loaded_docs:
                    store_client = FaissVectorStore(persist_dir=STORE_DIR)
                    store_client.build_from_documents(loaded_docs)
                    st.sidebar.success(f"🚀 Indexed {len(loaded_docs)} nodes!")
                    st.rerun()
                else:
                    st.sidebar.error("Parsed directory returned zero extraction points. Check your file reader matching patterns.")
            except Exception as e:
                st.sidebar.error(f"Ingestion Traceback Fault: {e}")
    else:
        st.sidebar.warning("Upload files first.")

current_vectors = get_vector_count()
if current_vectors > 0:
    st.sidebar.info(f"🟢 Active Index: `{current_vectors}` text chunks ready.")
else:
    st.sidebar.warning("🔴 Active Index: Empty. Upload files and click rebuild.")

st.header("🔍 Neural Semantic Search Framework")
interaction_mode = st.radio("Choose Processing Route:", ["📝 Context Synthesis", "💬 Intent Pipeline Q&A"])
user_input = st.text_input("Enter prompt context or specific data tracking query:")

if st.button("Run Model Pipeline 🚀") or user_input:
    if not user_input:
        st.warning("Please specify structural query strings.")
    elif not os.path.exists(os.path.join(STORE_DIR, "faiss.index")):
        st.info("No localized indexing vector index detected.")
    else:
        with st.spinner("Processing via Groq Engine..."):
            try:
                search_worker = RAGSearch(persist_dir=STORE_DIR)
                if interaction_mode == "📝 Context Synthesis":
                    refactored_query = f"Synthesize and outline an overall executive summary relating to: {user_input}"
                    model_response, attached_images = search_worker.search_and_summarize(refactored_query, top_k=5)
                else:
                    model_response, attached_images = search_worker.search_and_summarize(user_input, top_k=4)
                    
                st.subheader("System Generation Output:")
                st.info(model_response)
                
                if attached_images:
                    st.write("---")
                    st.subheader("🖼️ Extracted Topic Figures:")
                    for img_path in attached_images:
                        if os.path.exists(img_path):
                            col1, col2 = st.columns([1, 2])
                            with col1:
                                st.image(img_path, caption=os.path.basename(img_path), use_container_width=True)
                            with col2:
                                st.caption(f"**Associated File Reference:** `{img_path}`")
            except Exception as pipeline_fault:
                st.error(f"RAG Runtime Execution Pipeline Error: {pipeline_fault}")
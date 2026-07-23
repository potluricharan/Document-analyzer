
import os
import base64
from typing import Optional
from dotenv import load_dotenv
from src.vector_store import FaissVectorStore
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

# Load variables directly out of your local hidden environment configurations
load_dotenv()

class RAGSearch:
    def __init__(self, persist_dir: str = "faiss_store", embedding_model: str = "all-MiniLM-L6-v2", llm_model: Optional[str] = None):
        self.vectorstore = FaissVectorStore(persist_dir, embedding_model)
        self.vectorstore.load()
        
        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            raise ValueError("GROQ_API_KEY not found! Please check your local .env file configuration.")

        self.llm_model = (
            llm_model
            or os.getenv("GROQ_MODEL")
            or os.getenv("LLM_MODEL")
            or "llama-3.1-8b-instant"
        )

        self.llm = ChatGroq(api_key=groq_api_key, model_name=self.llm_model)
        print(f"[INFO] Groq LLM initialized with model: {self.llm_model}")

    def encode_image_to_base64(self, image_path: str) -> str:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")

    def search_and_summarize(self, query: str, top_k: int = 5) -> tuple:
        results = self.vectorstore.query(query, top_k=top_k)
        texts = []
        found_images = []
        
        for r in results:
            if r["metadata"]:
                texts.append(r["metadata"].get("text", ""))
                # Pull stored image paths if they exist in this chunk's metadata
                if "images" in r["metadata"] and r["metadata"]["images"]:
                    found_images.extend(r["metadata"]["images"])
        
        context = "\n\n".join(texts)
        if not context:
            return "No relevant documents found.", []
            
        prompt_text = f"""Summarize the following context for the query: '{query}'\n\nContext:\n{context}\n\nSummary:"""
        
        # Build multi-modal message payload
        content_payload = [{"type": "text", "text": prompt_text}]
        
        # Deduplicate list of images found
        unique_images = list(set(found_images))
        
        # If an image exists, convert and append the first one to avoid context length overflow
        if unique_images and os.path.exists(unique_images[0]):
            try:
                b64_image = self.encode_image_to_base64(unique_images[0])
                content_payload.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"}
                })
            except Exception as img_err:
                print(f"[WARN] Failed to encode image: {img_err}")

        message = HumanMessage(content=content_payload)
        try:
            response = self.llm.invoke([message])
        except Exception as exc:
            error_text = str(exc).lower()
            if "does not exist" in error_text or "model_not_found" in error_text or "404" in error_text:
                raise RuntimeError(
                    f"Groq model '{self.llm_model}' is unavailable or you do not have access to it. "
                    "Set GROQ_MODEL to a valid Groq model such as 'llama-3.1-8b-instant' and try again."
                ) from exc
            raise
        
        # Returns exactly 2 items as a tuple to satisfy streamlit unpacking expectations
        return response.content, unique_images

if __name__ == "__main__":
    rag_search = RAGSearch()
    query = "What is attention mechanism?"
    summary, images = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)
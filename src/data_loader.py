
import os
import fitz  # PyMuPDF
from pathlib import Path
from typing import List, Any
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders.excel import UnstructuredExcelLoader
from langchain_community.document_loaders import JSONLoader

IMAGE_OUTPUT_DIR = "./extracted_images"
os.makedirs(IMAGE_OUTPUT_DIR, exist_ok=True)

def load_all_documents(data_dir: str) -> List[Any]:
    # Use absolute pathing safe for all operating systems
    data_path = os.path.abspath(data_dir)
    print(f"[DEBUG] Scanning data path: {data_path}")
    documents = []

    if not os.path.exists(data_path):
        return documents

    # os.walk is platform-independent and foolproof on Windows absolute paths
    for root, _, files in os.walk(data_path):
        for file in files:
            file_path = os.path.join(root, file)
            file_lower = file.lower()

            # 1. Word Documents (.docx)
            if file_lower.endswith('.docx'):
                print(f"[DEBUG] Loading Word Document: {file}")
                try:
                    loader = Docx2txtLoader(file_path)
                    documents.extend(loader.load())
                except ImportError:
                    raise ImportError("The 'docx2txt' package is missing from your environment. Please run 'pip install docx2txt' in your terminal.")
                except Exception as e:
                    raise RuntimeError(f"Failed to read Word file '{file}': {str(e)}")

            # 2. PDF Files (With Image Extraction)
            elif file_lower.endswith('.pdf'):
                print(f"[DEBUG] Loading PDF: {file}")
                try:
                    loader = PyPDFLoader(file_path)
                    loaded = loader.load()
                    
                    doc = fitz.open(file_path)
                    for page_num in range(len(doc)):
                        page = doc[page_num]
                        image_list = page.get_images(full=True)
                        for img_index, img in enumerate(image_list):
                            xref = img[0]
                            base_image = doc.extract_image(xref)
                            image_bytes = base_image["image"]
                            image_ext = base_image["ext"]
                            
                            img_name = f"{Path(file).stem}_p{page_num+1}_img{img_index+1}.{image_ext}"
                            img_path = os.path.join(IMAGE_OUTPUT_DIR, img_name)
                            
                            with open(img_path, "wb") as f:
                                f.write(image_bytes)
                                
                            for chunk in loaded:
                                if chunk.metadata.get("page", 0) == page_num:
                                    if "images" not in chunk.metadata:
                                        chunk.metadata["images"] = []
                                    if img_path not in chunk.metadata["images"]:
                                        chunk.metadata["images"].append(img_path)
                    documents.extend(loaded)
                except Exception as e:
                    raise RuntimeError(f"Failed to read PDF '{file}': {str(e)}")

            # 3. Excel Files
            elif file_lower.endswith('.xlsx'):
                print(f"[DEBUG] Loading Excel: {file}")
                try:
                    loader = UnstructuredExcelLoader(file_path)
                    documents.extend(loader.load())
                except Exception as e:
                    raise RuntimeError(f"Failed to read Excel '{file}': {str(e)}")

            # 4. Text Files
            elif file_lower.endswith('.txt'):
                print(f"[DEBUG] Loading TXT: {file}")
                try:
                    loader = TextLoader(file_path, encoding='utf-8')
                    documents.extend(loader.load())
                except Exception as e:
                    raise RuntimeError(f"Failed to read Text file '{file}': {str(e)}")

    print(f"[DEBUG] Total successfully loaded chunks: {len(documents)}")
    return documents
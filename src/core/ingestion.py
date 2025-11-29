import os
import tempfile
import gdown
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import CHUNK_SIZE, CHUNK_OVERLAP
from src.db.vector_store import get_vectorstore, reset_vectorstore

def process_documents(drive_url: str, persist_directory: str, log_callback=None):
    """
    Downloads files from Google Drive, processes them, and stores them in the vector store.
    
    Args:
        drive_url: The Google Drive folder URL.
        persist_directory: Directory to store the ChromaDB.
        log_callback: Optional function to log progress (receives a string).
    
    Returns:
        int: Number of chunks ingested.
    """
    if log_callback is None:
        log_callback = lambda x: None

    # Reset DB for a fresh start
    reset_vectorstore(persist_directory)
    vectorstore = get_vectorstore(persist_directory)

    with tempfile.TemporaryDirectory() as temp_dir:
        log_callback("Downloading files from Drive...")
        # gdown might fail if URL is invalid, caller should handle exceptions
        gdown.download_folder(
            drive_url, output=temp_dir, quiet=True, use_cookies=False
        )

        log_callback("Reading documents...")
        loaders = {".pdf": PyPDFLoader, ".txt": TextLoader}
        raw_documents = []

        for root, _, files in os.walk(temp_dir):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in loaders:
                    try:
                        loader = loaders[ext](os.path.join(root, file))
                        raw_documents.extend(loader.load())
                    except Exception as e:
                        log_callback(f"Warning: Skipped {file}: {e}")

        if not raw_documents:
            raise ValueError("No compatible files found in the folder.")

        log_callback(f"Splitting {len(raw_documents)} documents...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
        )
        splits = text_splitter.split_documents(raw_documents)

        log_callback("Embedding into Vector Store...")
        vectorstore.add_documents(splits)
        
        return len(splits)


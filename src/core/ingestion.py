import os
import tempfile
import gdown
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    UnstructuredMarkdownLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import CHUNK_SIZE, CHUNK_OVERLAP, MAX_FOLDER_SIZE_MB
from src.db.vector_store import get_vectorstore, reset_vectorstore


def get_folder_size_mb(folder_path):
    """Calculate the total size of a folder in megabytes."""
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(folder_path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            # skip if it is symbolic link
            if not os.path.islink(fp):
                total_size += os.path.getsize(fp)
    return total_size / (1024 * 1024)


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
        # Note: gdown.download_folder downloads all files in the folder.
        # We cannot strictly prevent downloading binary files without API credentials,
        # but we will strictly filter them out during the loading phase.
        gdown.download_folder(drive_url, output=temp_dir, quiet=True, use_cookies=False)

        # Check total folder size
        folder_size_mb = get_folder_size_mb(temp_dir)
        if folder_size_mb > MAX_FOLDER_SIZE_MB:
            raise ValueError(
                f"Folder size ({folder_size_mb:.2f} MB) exceeds the limit of {MAX_FOLDER_SIZE_MB} MB."
            )

        log_callback(f"Folder size: {folder_size_mb:.2f} MB. Reading documents...")

        # Extended support for readable formats
        # Most code files can be treated as plain text
        text_loader_kwargs = {"autodetect_encoding": True}

        loaders = {
            # Documents
            ".pdf": PyPDFLoader,
            ".docx": Docx2txtLoader,
            ".doc": Docx2txtLoader,
            ".txt": lambda path: TextLoader(path, **text_loader_kwargs),
            ".rtf": lambda path: TextLoader(path, **text_loader_kwargs),
            # Markdown & Documentation
            ".md": lambda path: TextLoader(path, **text_loader_kwargs),
            ".markdown": lambda path: TextLoader(path, **text_loader_kwargs),
            ".rst": lambda path: TextLoader(path, **text_loader_kwargs),
            # Code - Python
            ".py": lambda path: TextLoader(path, **text_loader_kwargs),
            ".ipynb": lambda path: TextLoader(path, **text_loader_kwargs),
            # Code - Web
            ".html": lambda path: TextLoader(path, **text_loader_kwargs),
            ".css": lambda path: TextLoader(path, **text_loader_kwargs),
            ".js": lambda path: TextLoader(path, **text_loader_kwargs),
            ".jsx": lambda path: TextLoader(path, **text_loader_kwargs),
            ".ts": lambda path: TextLoader(path, **text_loader_kwargs),
            ".tsx": lambda path: TextLoader(path, **text_loader_kwargs),
            # Code - Data/Config
            ".json": lambda path: TextLoader(path, **text_loader_kwargs),
            ".yaml": lambda path: TextLoader(path, **text_loader_kwargs),
            ".yml": lambda path: TextLoader(path, **text_loader_kwargs),
            ".xml": lambda path: TextLoader(path, **text_loader_kwargs),
            ".csv": lambda path: TextLoader(path, **text_loader_kwargs),
            # Code - Other
            ".c": lambda path: TextLoader(path, **text_loader_kwargs),
            ".cpp": lambda path: TextLoader(path, **text_loader_kwargs),
            ".h": lambda path: TextLoader(path, **text_loader_kwargs),
            ".java": lambda path: TextLoader(path, **text_loader_kwargs),
            ".go": lambda path: TextLoader(path, **text_loader_kwargs),
            ".rs": lambda path: TextLoader(path, **text_loader_kwargs),
            ".sh": lambda path: TextLoader(path, **text_loader_kwargs),
            ".sql": lambda path: TextLoader(path, **text_loader_kwargs),
        }

        raw_documents = []
        skipped_files = 0

        for root, _, files in os.walk(temp_dir):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in loaders:
                    try:
                        loader = loaders[ext](os.path.join(root, file))
                        raw_documents.extend(loader.load())
                    except Exception as e:
                        log_callback(f"Warning: Failed to load {file}: {e}")
                else:
                    # Silently skip unsupported/binary files
                    skipped_files += 1

        if skipped_files > 0:
            log_callback(f"Skipped {skipped_files} unsupported/binary files.")

        if not raw_documents:
            raise ValueError("No compatible text documents found in the folder.")

        log_callback(f"Splitting {len(raw_documents)} documents...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
        )
        splits = text_splitter.split_documents(raw_documents)

        log_callback("Embedding into Vector Store...")
        vectorstore.add_documents(splits)

        return len(splits)

import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent.parent.resolve()
CHROMA_DB_DIR = BASE_DIR / "chroma_db"

# Model Configuration
EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4.1-mini"

# Text Splitter Configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Search Configuration
SEARCH_K = 4

# Ingestion Configuration
MAX_FOLDER_SIZE_MB = 500

# Environment Variables (can be accessed directly or via this wrapper)
def get_openai_api_key():
    return os.environ.get("OPENAI_API_KEY")

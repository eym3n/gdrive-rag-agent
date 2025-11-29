import os
import shutil
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from src.config import EMBEDDING_MODEL

def get_vectorstore(persist_directory: str):
    """
    Initialize and return a Chroma vector store instance.
    """
    embedding_function = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_function
    )

def reset_vectorstore(persist_directory: str):
    """
    Clear the vector store directory.
    """
    if os.path.exists(persist_directory):
        shutil.rmtree(persist_directory)


# Google Drive RAG Agent

This is a RAG (Retrieval-Augmented Generation) agent that can ingest documents from a public Google Drive folder and answer questions based on their content.

## Architecture

The project has been refactored into a modular structure:

- **src/core**: Contains the core logic for ingestion (`ingestion.py`) and the LangGraph agent (`agent.py`).
- **src/db**: Handles Vector Store interactions (ChromaDB).
- **src/ui**: Contains the Streamlit application code.
- **src/config.py**: Configuration settings.

## Setup

1. Install dependencies:
   ```bash
   uv pip install -r pyproject.toml
   # or if you use pip directly and pyproject.toml is supported, or manual install:
   pip install streamlit chromadb gdown langchain langchain-chroma langchain-community langchain-openai langchain-text-splitters langgraph
   ```

2. Set your OpenAI API Key:
   You can set it in the `.env` file or input it directly in the UI.

## Running the App

Run the main script:

```bash
python main.py
```

Or run with Streamlit directly:

```bash
streamlit run src/ui/streamlit_app.py
```

## Usage

1. Enter your OpenAI API Key in the sidebar.
2. Paste a **Public** Google Drive Folder URL.
3. Click "Process Folder".
4. Once processed, chat with your documents!


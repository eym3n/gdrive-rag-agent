# 📂 Google Drive RAG Agent

A powerful Retrieval-Augmented Generation (RAG) application that allows you to chat with your Google Drive documents. Built with **LangGraph**, **Streamlit**, and **ChromaDB**, this agent can ingest public Google Drive folders, create a knowledge base, and answer questions with context-aware responses.

## ✨ Features

- **Google Drive Ingestion**: Seamlessly download and process files from any *public* Google Drive folder.
  - **Supported Formats**:
    - **Documents**: PDF, DOCX, TXT, RTF
    - **Notes**: Markdown, RST
    - **Code**: Python, JS/TS, Java, C/C++, Go, Rust, SQL, Shell
    - **Data**: JSON, YAML, XML, CSV
- **RAG Architecture**: Uses OpenAI's embeddings and `gpt-4o` (configurable) to retrieve relevant information and generate accurate answers.
- **Persistent Memory**:
  - **Vector Store**: Document embeddings are stored locally using ChromaDB, persistent per session.
  - **Conversation History**: Chat history is persisted using SQLite, allowing you to close and reopen the browser without losing context.
- **Modular Design**: Clean separation of concerns (UI, Core Logic, Database) for easy maintenance and scalability.
- **Session Management**: Unique session IDs with the ability to reset and start fresh at any time.

## 🏗️ Architecture

The project follows a modular structure:

```
gdrive-rag-agent/
├── main.py                 # Application entry point
├── src/
│   ├── config.py           # Centralized configuration (Models, Paths, Constants)
│   ├── core/
│   │   ├── agent.py        # LangGraph agent definition & workflow
│   │   └── ingestion.py    # Google Drive download & document processing logic
│   ├── db/
│   │   └── vector_store.py # ChromaDB vector store management
│   └── ui/
│       └── streamlit_app.py # Streamlit frontend
├── checkpoints.db          # SQLite database for conversation persistence
├── chroma_db/              # Directory for vector store data
└── pyproject.toml          # Dependency management (uv)
```

## 🚀 Getting Started

### Prerequisites

- Python 3.13+
- [uv](https://github.com/astral-sh/uv) (recommended for dependency management) or `pip`
- An OpenAI API Key

### Installation

1.  **Clone the repository**:
    ```bash
    git clone <repository-url>
    cd gdrive-rag-agent
    ```

2.  **Install dependencies**:
    Using `uv` (fastest):
    ```bash
    uv sync
    ```
    
    Or using standard `pip`:
    ```bash
    pip install -r pyproject.toml
    ```
    *(Note: You may need to generate a requirements.txt from pyproject.toml if using pip directly, or install the packages listed in `pyproject.toml` manually.)*

3.  **Configure Environment**:
    Create a `.env` file in the root directory:
    ```bash
    touch .env
    ```
    
    Add your OpenAI API Key:
    ```env
    OPENAI_API_KEY=sk-proj-your-api-key-here
    ```

### Configuration

You can adjust model parameters and settings in `src/config.py`:

-   `LLM_MODEL`: The OpenAI model to use (e.g., `gpt-4o`, `gpt-4o-mini`).
-   `EMBEDDING_MODEL`: The embedding model (default: `text-embedding-3-small`).
-   `CHUNK_SIZE` & `CHUNK_OVERLAP`: Text splitting parameters.

## 🏃‍♂️ Usage

1.  **Run the Application**:
    ```bash
    # Using the entry point script
    python main.py
    
    # OR directly with Streamlit
    streamlit run src/ui/streamlit_app.py
    ```

2.  **Ingest Data**:
    -   Open the app in your browser (usually `http://localhost:8501`).
    -   Paste a **Public** Google Drive Folder URL in the sidebar.
    -   Click **🚀 Process Folder**.

3.  **Chat**:
    -   Once processing is complete, ask questions about your documents in the chat interface.
    -   The agent will retrieve relevant chunks and provide an answer.

4.  **Reset**:
    -   Click **🔄 Reset Session** in the sidebar to clear the vector store and start a new conversation session.

## 🛠️ Technology Stack

-   **Frontend**: [Streamlit](https://streamlit.io/)
-   **Orchestration**: [LangGraph](https://langchain-ai.github.io/langgraph/)
-   **Framework**: [LangChain](https://www.langchain.com/)
-   **Vector Store**: [ChromaDB](https://www.trychroma.com/)
-   **Embeddings & LLM**: [OpenAI](https://openai.com/)
-   **Dependency Management**: [uv](https://docs.astral.sh/uv/)

## ⚠️ Troubleshooting

-   **"Invalid parameter: messages with role 'tool'..."**: This usually happens if the message history state gets out of sync. Use the "Reset Session" button to clear the state.
-   **Google Drive Download Fails**: Ensure the folder is set to **"Anyone with the link"** (Public). Restricted folders cannot be accessed by `gdown` without authentication cookies.

## 📄 License

[MIT](LICENSE)

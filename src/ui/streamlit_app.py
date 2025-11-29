import streamlit as st
import os
import uuid
import sqlite3
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from src.config import CHROMA_DB_DIR
from src.core.ingestion import process_documents
from src.core.agent import create_agent
from src.db.vector_store import get_vectorstore, reset_vectorstore

# Load environment variables
load_dotenv()

def main():
    # --- PAGE CONFIGURATION ---
    st.set_page_config(page_title="Drive RAG Agent", page_icon="🤖", layout="wide")

    st.title("📂 Google Drive RAG Agent")
    st.markdown(
        """
        Enter a **Public** Google Drive Folder link below. The agent will read it into memory and answer your questions.
        
        **Supported Formats:**
        - 📄 **Documents:** PDF, DOCX, TXT, RTF
        - 📝 **Notes:** Markdown, RST
        - 💻 **Code:** Python, JS/TS, Java, C/C++, Go, Rust, SQL, Shell
        - 📊 **Data:** JSON, YAML, XML, CSV
        """
    )

    # --- SESSION STATE INITIALIZATION ---
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # We don't strictly need to store vectorstore object in session state if we can re-init it,
    # but we need to know if it's ready.
    if "is_vectorstore_ready" not in st.session_state:
        st.session_state.is_vectorstore_ready = False

    # Define persistence directory for this session
    # Using a unique directory per session to avoid collisions
    session_db_dir = os.path.join(
        CHROMA_DB_DIR, f"session_{st.session_state.session_id}"
    )
    checkpoints_db_path = "checkpoints.db"

    # --- SIDEBAR: CONFIG & INGESTION ---
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Check for API Key in environment
        if not os.environ.get("OPENAI_API_KEY"):
             st.error("⚠️ OPENAI_API_KEY not found in environment variables. Please add it to your .env file.")
             st.stop()
        else:
            st.success("✅ OpenAI API Key loaded from .env")

        st.divider()

        # 2. Drive URL Input
        drive_url = st.text_input("Google Drive Folder URL")

        # 3. Ingest Button
        if st.button("🚀 Process Folder"):
            if not drive_url:
                st.error("Please provide a Google Drive URL.")
            else:
                with st.status("Processing Drive Folder...", expanded=True) as status:
                    try:
                        # Callback to update UI from within logic
                        def status_update(msg):
                            st.write(msg)

                        num_chunks = process_documents(
                            drive_url=drive_url,
                            persist_directory=session_db_dir,
                            log_callback=status_update,
                        )

                        status.update(
                            label="Ready! Data Ingested.",
                            state="complete",
                            expanded=False,
                        )
                        st.success(f"Ingested {num_chunks} chunks into memory.")
                        
                        st.session_state.is_vectorstore_ready = True

                        # Clear existing agent so it gets recreated with new data
                        if "agent_app" in st.session_state:
                            del st.session_state.agent_app

                        # Add system message to history
                        st.session_state.messages.append(
                            AIMessage(
                                content=f"I have successfully read the folder. I am ready to answer questions!"
                            )
                        )

                    except Exception as e:
                        status.update(label="Error", state="error")
                        st.error(f"An error occurred: {str(e)}")
                        st.session_state.is_vectorstore_ready = False

        st.divider()
        
        # 4. Reset Button
        if st.button("🔄 Reset Session"):
            # Clear Vector Store
            reset_vectorstore(session_db_dir)
            
            # Generate new session ID
            st.session_state.session_id = str(uuid.uuid4())
            
            # Clear State
            st.session_state.messages = []
            st.session_state.is_vectorstore_ready = False
            if "agent_app" in st.session_state:
                del st.session_state.agent_app
                
            st.rerun()

    # --- CHAT INTERFACE ---

    # Display chat history
    for msg in st.session_state.messages:
        if isinstance(msg, HumanMessage):
            with st.chat_message("user"):
                st.write(msg.content)
        elif isinstance(msg, AIMessage):
            with st.chat_message("assistant"):
                st.write(msg.content)

    # Handle User Input
    if prompt := st.chat_input("Ask a question about your files..."):

        if not st.session_state.is_vectorstore_ready:
            st.error("⚠️ Please process a drive folder in the sidebar first!")
        else:
            # Add user message to UI
            st.chat_message("user").write(prompt)
            st.session_state.messages.append(HumanMessage(content=prompt))

            # Run Agent
            try:
                # Initialize agent if not already done or if we need to refresh
                if "agent_app" not in st.session_state:
                    vectorstore = get_vectorstore(session_db_dir)
                    
                    # Setup Checkpointer
                    conn = sqlite3.connect(checkpoints_db_path, check_same_thread=False)
                    checkpointer = SqliteSaver(conn)
                    
                    st.session_state.agent_app = create_agent(
                        vectorstore, checkpointer=checkpointer
                    )

                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        # Use session_id as thread_id for checkpointer
                        config = {
                            "configurable": {"thread_id": st.session_state.session_id}
                        }
                        
                        final_state = st.session_state.agent_app.invoke(
                            {"messages": [st.session_state.messages[-1]]}, config=config
                        )
                        response = final_state["messages"][-1]
                        st.write(response.content)
                        
                        # Sync Streamlit state with Agent state
                        st.session_state.messages = final_state["messages"]
            except Exception as e:
                st.error(f"Error during generation: {e}")


if __name__ == "__main__":
    main()

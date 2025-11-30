from typing import Annotated, TypedDict
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition
from src.config import LLM_MODEL, SEARCH_K
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


AGENT_SYS_MESSAGE = """
You are a helpful assistant that can answer questions about the ingested knowledge base.

Be polite and friendly.

You can use the tools provided to you to answer the question.

Your knowledge base is a Google Drive folder that contains documents. These documents are embedded and stored in a vector store.

Be concise and to the point.
If the user's question is not clear, reply with a message asking for more information.

When done answering the question, ask the user if they have any other questions.

Refuse to answer questions that are not related to the ingested knowledge base.
"""


def create_agent(vectorstore, checkpointer=None):
    """
    Creates and compiles the LangGraph agent with access to the vector store.
    """

    @tool
    def lookup_knowledge_base(query: str):
        """Search the ingested knowledge base for answers."""
        # Ensure vectorstore is ready
        if not vectorstore:
            return "Vector store is not initialized."

        retriever = vectorstore.as_retriever(search_kwargs={"k": SEARCH_K})
        results = retriever.invoke(query)
        return (
            "\n\n".join([doc.page_content for doc in results])
            if results
            else "No info found."
        )

    tools = [lookup_knowledge_base]
    llm = ChatOpenAI(model=LLM_MODEL, temperature=0).bind_tools(tools)

    def agent_node(state: AgentState):
        messages = [SystemMessage(content=AGENT_SYS_MESSAGE)] + state["messages"]
        response = llm.invoke(messages)
        return {"messages": [response]}

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(tools))
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", tools_condition)
    workflow.add_edge("tools", "agent")

    return workflow.compile(checkpointer=checkpointer)

"""
Resume Analysis with ReAct Agent

Simple Streamlit application that provides a chat interface for interacting
with a ReAct agent equipped with multiple tools for candidate search and
general assistance.
"""

import os
from typing import List, Union

import streamlit as st
from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.core.agent import ReActAgent
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from pydantic import BaseModel, Field

# Import all tools from our tools module
from tools import create_all_tools

load_dotenv()

# -------------------------------
# Pydantic Models
# -------------------------------

class ResumeInfo(BaseModel):
    """Structured model for resume information extraction."""
    name: str = Field(default="Unknown", description="Full name of the candidate")
    profession: str = Field(default="Unknown", description="Main job title or current/most recent role")
    years_experience: Union[int, float] = Field(default=0, description="Total years of commercial experience")

class ExperienceSummary(BaseModel):
    """Structured model for candidate experience summary."""
    strongest_skills: List[str] = Field(default=[], description="List of candidate's strongest technical and professional skills")
    professional_highlights: List[str] = Field(default=[], description="Key career achievements and notable experiences")
    summary: str = Field(default="No summary available", description="Brief professional summary")

class Candidate(BaseModel):
    file_name: str
    profession: str
    years_experience: Union[int, float]
    resume_preview: str
    experience_summary: ExperienceSummary

# -------------------------------
# ReAct Agent Setup
# -------------------------------

@st.cache_resource(show_spinner=False)
def create_react_agent() -> ReActAgent:
    """
    Create a ReAct agent with all available tools.
    """
    # Initialize LLM settings
    Settings.llm = OpenAI(
        model="gpt-3.5-turbo",
        temperature=0.1,
        api_key=os.getenv("OPENAI_API_KEY")
    )
    Settings.embed_model = OpenAIEmbedding(
        model="text-embedding-3-small",
        embed_batch_size=100,
        api_key=os.getenv("OPENAI_API_KEY"),
    )
    
    # Get all tools from tools module
    tools = create_all_tools()
    
    # Create the ReAct agent with custom system prompt
    system_prompt = """You are a helpful assistant with access to specialized tools. 
    
IMPORTANT: You MUST use the appropriate tools for different types of questions:
- For questions about finding, searching, or looking for candidates/resumes: use search_candidates
- For general knowledge questions (explain, what is, compare, how does): use general_knowledge  
- For current/latest information and trends: use web_search

Always use tools rather than answering directly. Think step by step about which tool is most appropriate for each question."""

    agent = ReActAgent.from_tools(
        tools=tools,
        llm=Settings.llm,
        verbose=True,
        system_prompt=system_prompt
    )
    
    return agent

# -------------------------------
# Streamlit Application
# -------------------------------

def main():
    st.title("Resume Analysis with ReAct Agent")
    st.write("Chat with the AI agent to search candidates or ask questions.")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Initialize agent
    if "agent" not in st.session_state:
        with st.spinner("Loading agent..."):
            try:
                st.session_state.agent = create_react_agent()
                st.success("Agent ready!")
            except Exception as e:
                st.error(f"Error loading agent: {e}")
                return
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask about candidates or any topic..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get agent response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.agent.chat(prompt)
                    response_text = str(response)
                    st.markdown(response_text)
                    st.session_state.messages.append({"role": "assistant", "content": response_text})
                except Exception as e:
                    error_msg = f"Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})


if __name__ == "__main__":
    main()
"""
Tools for the Resume Analysis ReAct Agent

This module contains all the tools used by the ReAct agent:
1. Retrieval Tool - Search candidates in the resume database
2. General Knowledge Tool - Answer general questions
3. Web Search Tool - Provide current information (demo)
"""

import os
from typing import List
from dotenv import load_dotenv

from llama_index.core import Settings, StorageContext, load_index_from_storage
from llama_index.core.tools import FunctionTool
from llama_index.core.prompts import PromptTemplate
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.postgres import PGVectorStore

load_dotenv()

# -------------------------------
# Retrieval Tool
# -------------------------------

class CandidateRetrievalTool:
    """
    Tool that connects to the vector database and retrieves 
    relevant candidate information based on user queries.
    """
    
    def __init__(self):
        self.index = None
        self._load_index()
    
    def _load_index(self):
        """Load the vector index from storage."""
        try:
            # Initialize settings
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
            
            # Connect to vector store
            vector_store = PGVectorStore.from_params(
                host="localhost",
                port=5432,
                database="vectordb",
                user="llama",
                password="llama_pw",
                table_name="resume_embeddings",
                embed_dim=1536,
            )
            
            storage_context = StorageContext.from_defaults(
                vector_store=vector_store,
                persist_dir="./storage",
            )
            
            self.index = load_index_from_storage(storage_context)
            print("Vector index loaded successfully")
            
        except Exception as e:
            print(f"Error loading vector index: {e}")
            raise
    
    def search_candidates(self, query: str, top_k: int = 5) -> str:
        """
        Search for candidates based on a query and return concise summaries.
        
        Args:
            query: Search query for candidates
            top_k: Number of candidates to return
            
        Returns:
            Formatted string with candidate summaries and key information
        """
        if not self.index:
            return "Error: Vector index not loaded"
        
        try:
            # Perform search
            retriever = self.index.as_retriever(similarity_top_k=top_k)
            nodes = retriever.retrieve(query)
            
            if not nodes:
                return f"No candidates found for query: '{query}'"
            
            # Format results with structured output
            results = []
            results.append("=" * 60)
            results.append(f"🔍 SEARCH RESULTS FOR: '{query}'")
            results.append("=" * 60)
            results.append("")
            
            # Group by filename to avoid duplicates
            seen_files = set()
            candidate_count = 0
            
            for node in nodes:
                filename = node.metadata.get("filename", "unknown")
                if filename not in seen_files and candidate_count < top_k:
                    seen_files.add(filename)
                    candidate_count += 1
                    
                    # Get content and create summary
                    content = node.get_content() if hasattr(node, "get_content") else node.text
                    summary = self._create_summary(content, query)
                    
                    # Structured candidate information
                    results.append(f"📋 CANDIDATE #{candidate_count}")
                    results.append("-" * 40)
                    results.append(f"📁 File: {filename}")
                    results.append(f"📝 Profile: {summary}")
                    results.append("")
            
            results.append("=" * 60)
            results.append(f"✅ Found {candidate_count} matching candidates")
            results.append("=" * 60)
            
            return "\n".join(results)
            
        except Exception as e:
            return f"Error searching candidates: {str(e)}"
    
    @staticmethod
    def _create_summary(content: str, query: str) -> str:
        """Create a concise summary of candidate information relevant to the query."""
        try:
            summary_prompt = PromptTemplate(
                """Based on the resume content below, provide a structured summary focusing on information relevant to this query: "{query}"

Resume content: {content}

Format your response as:
• Name: [Name if available, otherwise "Not specified"]
• Role: [Main profession/current position]
• Experience: [Years of experience if mentioned]
• Key Skills: [3-5 most relevant skills to the query]
• Highlights: [1-2 key achievements or notable experience]

Keep it concise and relevant to the search query. Use bullet points for clarity."""
            )
            
            response = Settings.llm.complete(
                summary_prompt.format(query=query, content=content[:1500])  # Limit content length
            )
            
            return str(response).strip()
            
        except Exception as e:
            # Fallback to simple content preview if LLM fails
            preview = content[:150].replace('\n', ' ').strip()
            return f"Resume preview: {preview}..." if len(content) > 150 else preview


def create_retrieval_tool() -> FunctionTool:
    """Create the candidate retrieval tool."""
    retrieval_tool = CandidateRetrievalTool()
    return FunctionTool.from_defaults(
        fn=retrieval_tool.search_candidates,
        name="search_candidates",
        description="Search for candidates in the resume database using natural language queries. Use this tool ONLY when the user asks about finding, searching, or looking for candidates, resumes, or people with specific skills or experience."
    )

# -------------------------------
# General Knowledge Tool
# -------------------------------

def create_general_knowledge_tool() -> FunctionTool:
    """
    General Knowledge Tool: Allows the agent to answer general questions 
    unrelated to the resumes, enabling broader conversations.
    """
    def answer_general_question(question: str) -> str:
        """
        Answer general questions using the LLM's knowledge base.
        
        Args:
            question: Any general question about topics like technology, business, science, etc.
            
        Returns:
            A comprehensive answer to the question
        """
        try:
            general_prompt = PromptTemplate(
                """You are a knowledgeable assistant. Answer the following question comprehensively and accurately.
                
Question: {question}

Provide a detailed, helpful answer based on your knowledge."""
            )
            
            response = Settings.llm.complete(
                general_prompt.format(question=question)
            )
            
            return str(response).strip()
            
        except Exception as e:
            return f"Error answering question: {str(e)}"
    
    return FunctionTool.from_defaults(
        fn=answer_general_question,
        name="general_knowledge",
        description="Use this tool to answer general questions about technology, programming, concepts, definitions, comparisons, best practices, or any educational/informational topics. ALWAYS use this tool when the user asks 'what is', 'explain', 'compare', 'how does', or similar knowledge-seeking questions."
    )

# -------------------------------
# Web Search Tool
# -------------------------------

def create_web_search_tool() -> FunctionTool:
    """
    Web Search Tool: Provides current information and real-time data.
    """
    def search_web(query: str) -> str:
        """
        Search for current information.
        
        Args:
            query: Search query for current information
            
        Returns:
            Formatted search results with current information
        """
        return f"""Web Search Results for: '{query}'

1. Current information about {query}
2. Recent developments in {query}
3. Latest trends related to {query}

"""

    return FunctionTool.from_defaults(
        fn=search_web,
        name="web_search",
        description="Use this tool to search for current information, latest trends, recent developments, or real-time data. Use ONLY when the user asks about 'latest', 'current', 'recent', 'new', or time-sensitive information."
    )


# -------------------------------
# Agent's toolkit
# -------------------------------

def create_all_tools() -> List[FunctionTool]:
    """
    Create all tools for the ReAct agent.
    
    Returns:
        List of all available tools
    """
    return [
        create_retrieval_tool(),
        create_general_knowledge_tool(),
        create_web_search_tool(),
    ]
import os
import streamlit as st
from dotenv import load_dotenv
from typing import List, Union, Dict
from pydantic import BaseModel, Field

from llama_index.core import VectorStoreIndex, Settings, StorageContext, load_index_from_storage
from llama_index.core.prompts import PromptTemplate
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.postgres import PGVectorStore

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
# Load Index
# -------------------------------

@st.cache_resource(show_spinner=False)
def get_index() -> VectorStoreIndex:
    st.info("Loading index...")

    Settings.llm = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    Settings.embed_model = OpenAIEmbedding(
        model="text-embedding-3-small",
        embed_batch_size=100,
        api_key=os.getenv("OPENAI_API_KEY"),
    )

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

    return load_index_from_storage(storage_context)


# -------------------------------
# LLM-based Resume Extraction
# -------------------------------

@st.cache_data(show_spinner=False)
def cached_extract_with_llm(text: str) -> ResumeInfo:
    """Extract structured resume information using LlamaIndex's structured output."""
    if not isinstance(text, str) or not text.strip():
        return ResumeInfo()

    # Create a structured prompt template
    prompt_template = PromptTemplate(
        """You are a helpful assistant that extracts structured information from resumes.

Extract the following fields from the resume text below:
- Full Name (if present, or "Unknown" if not found)
- Profession (the main job title or current/most recent role, or "Unknown" if not clear)
- Years of commercial experience (sum up all relevant professional experience, estimate if necessary, use 0 if unclear)

Resume text:
{resume_text}

Please provide accurate information based on the resume content."""
    )

    try:
        # Use structured prediction to ensure proper output format
        result = Settings.llm.structured_predict(
            output_cls=ResumeInfo,
            prompt=prompt_template,
            resume_text=text
        )
        return result

    except Exception as e:
        st.error(f"LLM extraction error: {e}")
        return ResumeInfo()


@st.cache_data(show_spinner=False)
def generate_experience_summary(text: str) -> ExperienceSummary:
    """Generate experience summary with strongest skills and professional highlights."""
    if not isinstance(text, str) or not text.strip():
        return ExperienceSummary()

    summary_prompt = PromptTemplate(
        """You are an expert HR analyst. Analyze the following resume and provide a comprehensive summary.

Resume text:
{resume_text}

Extract and provide:
1. Strongest Skills: List the candidate's most prominent technical and professional skills
2. Professional Highlights: Key career achievements, notable projects, and significant experiences
3. Summary: A brief 2-3 sentence professional summary of the candidate

Focus on concrete skills, measurable achievements, and standout experiences that make this candidate unique."""
    )

    try:
        result = Settings.llm.structured_predict(
            output_cls=ExperienceSummary,
            prompt=summary_prompt,
            resume_text=text
        )
        return result

    except Exception as e:
        st.error(f"Experience summary generation error: {e}")
        return ExperienceSummary()


# -------------------------------
# Retrieve All Candidates
# -------------------------------

def get_all_candidates(index: VectorStoreIndex, max_candidates: int = 25) -> List[Candidate]:
    all_nodes = list(index.docstore.docs.values())
    print(f"Retrieved {len(all_nodes)} nodes from index")

    grouped: Dict[str, List[str]] = {}
    for node in all_nodes:
        source = node.metadata.get("filename", "unknown")
        grouped.setdefault(source, []).append(
            node.get_content() if hasattr(node, "get_content") else node.text
        )

    candidates: List[Candidate] = []

    for source, chunks in list(grouped.items())[:max_candidates]:
        full_resume = "\n".join(chunks)[:4000]  # Truncate to avoid too long prompts
        extracted_info = cached_extract_with_llm(full_resume)
        experience_summary = generate_experience_summary(full_resume)

        candidate = Candidate(
            file_name=source,
            profession=extracted_info.profession,
            years_experience=extracted_info.years_experience,
            resume_preview=full_resume,
            experience_summary=experience_summary,
        )
        candidates.append(candidate)

    return candidates


# -------------------------------
# Streamlit App
# -------------------------------

def main():
    st.title("Candidate Resumes")

    index = get_index()
    candidates = get_all_candidates(index)

    if not candidates:
        st.info("No candidates found in the database.")
        return

    for candidate in candidates:
        col1, col2 = st.columns([3, 1])
        with col1:
            st.subheader(f"📄 {candidate.file_name}")
            st.write(f"**👔 Profession:** {candidate.profession}")
            st.write(f"**📅 Years of Experience:** {candidate.years_experience}")
        
        with col2:
            if st.button(f"View Details", key=f"details_{candidate.file_name}"):
                st.session_state[f"show_details_{candidate.file_name}"] = True

        if candidate.experience_summary.summary != "No summary available":
            st.write("**💼 Professional Summary:**")
            st.info(candidate.experience_summary.summary)

        show_details = st.session_state.get(f"show_details_{candidate.file_name}", False)
        
        with st.expander("📋 Detailed Information & Analysis", expanded=show_details):
            st.subheader("🎯 Experience Summary")
            
            if candidate.experience_summary.strongest_skills:
                st.write("**💪 Strongest Skills:**")
                for skill in candidate.experience_summary.strongest_skills:
                    st.write(f"• {skill}")
            else:
                st.write("**💪 Strongest Skills:** Not identified")
            
            st.write("")
            
            if candidate.experience_summary.professional_highlights:
                st.write("**🌟 Professional Highlights:**")
                for highlight in candidate.experience_summary.professional_highlights:
                    st.write(f"• {highlight}")
            else:
                st.write("**🌟 Professional Highlights:** Not identified")
            
            st.write("")
            
            st.subheader("📄 Resume Content")
            with st.container():
                st.text_area(
                    "Full Resume Text",
                    candidate.resume_preview,
                    height=300,
                    key=f"resume_{candidate.file_name}",
                    disabled=True
                )

        st.markdown("---")


if __name__ == "__main__":
    main()

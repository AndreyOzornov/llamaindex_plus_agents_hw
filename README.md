# Resume Analysis with ReAct Agent

A simple implementation of LlamaIndex + Agents practical task with clean architecture.

## Architecture

```
app.py          # Streamlit UI and agent setup
tools.py        # All ReAct agent tools
├── Retrieval Tool      # Search candidates in database
├── General Knowledge   # Answer general questions  
└── Web Search Tool     # Current information
```

## What it does

- **Retrieval Tool**: Searches candidates in the resume database with concise summaries
- **General Knowledge Tool**: Answers general questions using LLM knowledge
- **Web Search Tool**: Provides current information
- **ReAct Agent**: Intelligently combines all tools based on user queries

## Quick Start

1. **Setup environment:**
```bash
pip install -r requirements.txt
```

2. **Add OpenAI API key to `.env`:**
```
OPENAI_API_KEY=your_key_here
```

3. **Start database:**
```bash
docker-compose up -d
```

4. **Run the app:**
```bash
streamlit run app.py
```

## Usage Examples

Chat with the agent using these example prompts:

### 🔍 Retrieval Tool (Candidate Search)
The agent will use this tool for queries about finding candidates in the resume database:

- **Skill-based search**: "Find Python developers with machine learning experience"
- **Experience level**: "Show me senior software engineers with 5+ years experience"
- **Technology stack**: "Find candidates who know React and Node.js"
- **Role-specific**: "Search for data scientists with experience in deep learning"
- **Industry experience**: "Find developers who have worked in fintech or banking"
- **Specific skills**: "Show me candidates with AWS and Docker experience"
- **Language requirements**: "Find developers who know both Python and Java"

### 🧠 General Knowledge Tool
The agent will use this tool for general questions not related to candidate search:

- **Technology concepts**: "What is the difference between supervised and unsupervised learning?"
- **Programming concepts**: "Explain the difference between REST and GraphQL APIs"
- **Best practices**: "What are the SOLID principles in software development?"
- **Industry knowledge**: "What is DevOps and why is it important?"
- **Technical comparisons**: "Compare React vs Vue.js for frontend development"
- **Career advice**: "What skills should a junior developer focus on?"
- **Architecture patterns**: "Explain microservices architecture and its benefits"

### 🌐 Web Search Tool
The agent will use this tool for queries about current information and trends:

- **Current trends**: "What are the latest AI trends in 2024?"
- **Technology updates**: "What's new in Python 3.12?"
- **Market information**: "Current job market trends for software developers"
- **Recent developments**: "Latest updates in machine learning frameworks"
- **Industry news**: "Recent developments in cloud computing"
- **Tool comparisons**: "Current best practices for CI/CD in 2024"

## File Structure

- `app.py` (120 lines) - Clean Streamlit interface and agent setup
- `tools.py` (220 lines) - All tools in one organized file
- `requirements.txt` - Dependencies
- `docker-compose.yaml` - Database setup
- `.env` - Environment variables
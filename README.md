# Finance Chatbot (FinanceSense)

This project is a starter advanced finance chatbot designed for an academic project.
It includes a FastAPI backend and a simple static frontend that communicates with the backend.
The backend supports:
- Using OpenAI's API if `OPENAI_API_KEY` is set (recommended for best responses).
- A fallback TF-IDF retrieval + rule-based synthesizer when no API key is present.

## Features
- Retrieval-augmented responses from a small local finance knowledge base (`data/finance_faqs.json`).
- Configurable LLM model and system prompts.
- Conversation memory per session (in-memory).
- Easy to run locally or inside Docker.

## Quick start (local)
1. Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the backend:
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```
5. Open `frontend/index.html` in your browser and point the client to `http://localhost:8000`.


## Project structure
- `app/` - FastAPI backend
- `frontend/` - Simple static client
- `data/` - Small local knowledge base for RAG
- `requirements.txt` - Python dependencies



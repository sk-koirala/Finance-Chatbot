from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
import os, json
from dotenv import load_dotenv
load_dotenv()
app = FastAPI(title='FinanceSense Chatbot')

OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
OPENAI_MODEL = os.getenv('OPENAI_MODEL', 'gpt-4o')

# Simple in-memory conversation store (per session)
conversations = {}

class ChatRequest(BaseModel):
    message: str
    session_id: str = 'default'

# Load knowledge base and prepare a simple TF-IDF retriever
KB_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'finance_faqs.json')
try:
    with open(KB_PATH, 'r', encoding='utf-8') as f:
        KB = json.load(f)
except Exception:
    KB = []

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    import numpy as np
    docs = [item['answer'] + ' ' + item.get('question','') for item in KB]
    if docs:
        vectorizer = TfidfVectorizer(stop_words='english', max_features=2000)
        X = vectorizer.fit_transform(docs)
    else:
        vectorizer = None
        X = None
except Exception as e:
    vectorizer = None
    X = None

def retrieve(query, topk=3):
    if vectorizer is None or X is None or X.shape[0]==0:
        return []
    v = vectorizer.transform([query])
    scores = (X @ v.T).toarray().ravel()
    idx = list(reversed(scores.argsort()))[:topk]
    results = []
    for i in idx:
        if scores[i] > 0:
            results.append({'score': float(scores[i]), 'doc': KB[i]})
    return results

@app.post('/chat')
async def chat_endpoint(req: ChatRequest):
    msg = req.message
    sid = req.session_id
    # append to conversation
    conversations.setdefault(sid, []).append({'role':'user','content':msg})

    # Retrieval
    hits = retrieve(msg, topk=3)
    context_text = ''
    if hits:
        context_text = '\n\n'.join([f"Q: {h['doc'].get('question','')}\nA: {h['doc'].get('answer','')}" for h in hits])

    # If OpenAI key present, call API; else fallback to rule-based response
    if OPENAI_API_KEY:
        try:
            import openai, asyncio
            openai.api_key = OPENAI_API_KEY
            system_prompt = os.getenv('SYSTEM_PROMPT','You are FinanceSense, an expert financial assistant. Provide clear, concise, and well-cited answers. If unsure, say you are unsure and suggest steps.')
            # Compose messages
            messages = [
                {'role':'system','content':system_prompt},
                {'role':'system','content':'Context (retrieved docs):\n' + (context_text or 'None')},
            ]
            # include last few messages from the conversation
            for m in conversations[sid][-6:]:
                messages.append({'role': m['role'], 'content': m['content']})
            resp = await asyncio.get_event_loop().run_in_executor(None, lambda: openai.ChatCompletion.create(
                model=OPENAI_MODEL,
                messages=messages,
                max_tokens=512,
                temperature=0.2
            ))
            reply = resp['choices'][0]['message']['content'].strip()
        except Exception as e:
            reply = f"[Error calling OpenAI API] {e}"
    else:
        # Fallback: synthesize a reply using retrieved docs
        if context_text:
            reply = "I found some relevant information:\n\n" + context_text + "\n\nIf you want a more detailed explanation or examples (calculations, code), run the server with an OpenAI API key to enable LLM answers."
        else:
            # simple rule-based responses for common finance intents
            q = msg.lower()
            if 'stock' in q or 'share' in q:
                reply = "Stocks (equities) represent ownership in a company. Key concepts: market capitalization, P/E ratio, dividends, liquidity, and volatility. For valuation you can use DCF or comparables. If you provide a specific ticker and region, I can explain typical metrics to inspect."
            elif 'what is' in q or 'define' in q or 'meaning' in q:
                reply = "Tell me the term you want defined (e.g., 'beta', 'volatility', 'ebitda') and I'll explain concisely."
            else:
                reply = "I don't have a model API key configured, and couldn't find documents matching your query. Try simpler queries (e.g., 'define ebitda', 'how to value a stock') or set OPENAI_API_KEY to enable LLM answers."

    conversations[sid].append({'role':'assistant','content':reply})
    return {'reply': reply}

@app.get('/health')
async def health():
    return {'status':'ok'}

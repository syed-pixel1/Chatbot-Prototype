# AssistBot — Prototype FAQ Chatbot (Core Logic)

A working chatbot prototype built with a **Rules + NLP hybrid** approach, with an
**optional LLM (OpenAI/Anthropic) fallback layer**. Runs fully offline/free — no
API key required to work.

## 🧠 Architecture

```
User message
   │
   ▼
[1] RULE-BASED LAYER  ──► greetings / thanks / goodbye / identity  → instant reply
   │ (no match)
   ▼
[2] NLP INTENT MATCHING ──► TF-IDF + Cosine Similarity vs FAQ dataset
   │                         → best match if confidence ≥ threshold
   │ (low confidence)
   ▼
[3] LOCAL LLM FALLBACK ──► small open-source model (Qwen2.5-0.5B-Instruct)
   │                        runs on YOUR computer — no API key, no internet
   │                        needed after the first download (~1GB, one-time)
   │ (fails / disabled)
   ▼
[4] Default fallback message
```

No API key, no billing, no internet dependency after setup — everything
runs locally on your machine.

## 📁 Files

| File | Purpose |
|---|---|
| `chatbot.py` | Core logic — rule engine, TF-IDF FAQ matching, optional LLM fallback, terminal chat loop |
| `app_web.py` | Streamlit hosted web demo (reuses `chatbot.py` logic) |
| `faqs.json` | Sample FAQ dataset (edit this for your own domain) |
| `requirements.txt` | Python dependencies |

## ▶️ How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run in terminal
```bash
python chatbot.py
```

### 3. Run as a hosted web demo (recommended for presentation)
```bash
streamlit run app_web.py
```
This opens a browser chat UI at `http://localhost:8501`.

### 4. First time asking a question outside faqs.json
The first time the local model is needed, it will automatically download
(~1GB, one time only) and then run fully offline from then on. This may take
a minute or two the very first time — subsequent runs are instant since it's
cached on your computer.

## ✏️ Customizing FAQs
Edit `faqs.json` — each entry needs `intent`, `question`, and `answer`. Add as
many as you like; the TF-IDF matcher automatically re-indexes them.

## 📤 Pushing to GitHub

```bash
cd chatbot-prototype
git init
git add .
git commit -m "Initial working chatbot prototype"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

## ✅ Deliverables covered
- Python setup ✔
- Rules + NLP hybrid logic (with local open-source LLM fallback, no API key) ✔
- Intent-matching / query-detection code ✔
- FAQ response generation logic (RAG-lite using local LLM as context-grounded fallback) ✔
- Working prototype: terminal script **and** hosted Streamlit demo ✔

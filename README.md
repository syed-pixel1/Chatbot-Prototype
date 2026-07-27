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
[3] LLM FALLBACK (optional) ──► only runs if OPENAI_API_KEY or ANTHROPIC_API_KEY
   │                             is set; uses top FAQs as context (RAG-lite)
   │ (no key / fails)
   ▼
[4] Default fallback message
```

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

### 4. (Optional) Enable LLM fallback
Only needed if you want smarter answers for questions not in `faqs.json`.
```bash
# Windows (PowerShell)
$env:OPENAI_API_KEY="your-key-here"

# Mac/Linux
export OPENAI_API_KEY="your-key-here"
```
If no key is set, the bot still works perfectly using rules + NLP only.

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
- Rules + NLP hybrid logic (with optional LLM API integration) ✔
- Intent-matching / query-detection code ✔
- FAQ response generation logic (RAG-lite when LLM key is present) ✔
- Working prototype: terminal script **and** hosted Streamlit demo ✔

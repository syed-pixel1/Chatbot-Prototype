"""
Prototype Chatbot - Core Logic
--------------------------------
Hybrid architecture:
  1. RULE-BASED layer      -> handles greetings, thanks, goodbye, small talk instantly (no ML needed)
  2. NLP / INTENT MATCHING -> TF-IDF + Cosine Similarity to find the closest matching FAQ
  3. LLM FALLBACK (optional) -> if an OpenAI or Anthropic API key is set as an environment
                                variable, and the FAQ match confidence is low, the LLM is
                                used to generate a more natural answer (RAG-lite: we pass
                                the closest FAQs as context so the LLM stays grounded).

This design means the bot WORKS EVEN WITHOUT ANY API KEY (pure rules + NLP),
which makes it safe and reliable for a live demo / submission.

Run:
    python chatbot.py
"""

import json
import os
import re
import string
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# 1. CONFIG
# ---------------------------------------------------------------------------
FAQ_FILE = os.path.join(os.path.dirname(__file__), "faqs.json")
CONFIDENCE_THRESHOLD = 0.30       # below this -> fallback / "I don't know" message
BOT_NAME = "AssistBot"

# Optional LLM support - the bot works fine even if these are not set.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")


# ---------------------------------------------------------------------------
# 2. TEXT PREPROCESSING (simple NLP cleaning)
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Lowercase, strip punctuation/extra spaces for consistent matching."""
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text)
    return text


# ---------------------------------------------------------------------------
# 3. RULE-BASED INTENTS (fast path, no ML needed)
# ---------------------------------------------------------------------------
RULE_INTENTS = {
    "greeting": {
        "patterns": ["hi", "hello", "hey", "good morning", "good evening", "salam", "assalam o alaikum"],
        "responses": [f"Hello! I'm {BOT_NAME}. How can I help you today?"],
    },
    "goodbye": {
        "patterns": ["bye", "goodbye", "see you", "exit", "quit", "khuda hafiz", "allah hafiz"],
        "responses": ["Goodbye! Have a great day. 👋"],
    },
    "thanks": {
        "patterns": ["thanks", "thank you", "shukriya", "thanx"],
        "responses": ["You're welcome! Is there anything else I can help with?"],
    },
    "bot_identity": {
        "patterns": ["who are you", "what are you", "your name"],
        "responses": [f"I'm {BOT_NAME}, a prototype support chatbot built to answer your FAQs."],
    },
}


def match_rule_intent(user_text: str):
    """Check if the message matches a simple rule-based intent (exact/substring match)."""
    cleaned = clean_text(user_text)
    for intent, data in RULE_INTENTS.items():
        for pattern in data["patterns"]:
            if pattern in cleaned:
                return intent, data["responses"][0]
    return None, None


# ---------------------------------------------------------------------------
# 4. NLP / INTENT MATCHING (TF-IDF + Cosine Similarity) for FAQ retrieval
# ---------------------------------------------------------------------------
class FAQEngine:
    def __init__(self, faq_path: str):
        with open(faq_path, "r", encoding="utf-8") as f:
            self.faqs = json.load(f)

        self.questions = [clean_text(item["question"]) for item in self.faqs]
        self.vectorizer = TfidfVectorizer()
        self.question_vectors = self.vectorizer.fit_transform(self.questions)

    def find_best_match(self, user_text: str):
        """Return (best_faq_dict, confidence_score, top_matches_list)."""
        cleaned = clean_text(user_text)
        user_vector = self.vectorizer.transform([cleaned])
        similarities = cosine_similarity(user_vector, self.question_vectors).flatten()

        # Get index of best match
        best_idx = similarities.argmax()
        best_score = similarities[best_idx]

        # Get top 3 matches (useful as context for optional LLM fallback / debugging)
        top_indices = similarities.argsort()[::-1][:3]
        top_matches = [(self.faqs[i], similarities[i]) for i in top_indices]

        return self.faqs[best_idx], best_score, top_matches


# ---------------------------------------------------------------------------
# 5. OPTIONAL LLM FALLBACK (used only if API key present AND confidence is low)
# ---------------------------------------------------------------------------
def llm_fallback_response(user_text: str, context_faqs) -> str:
    """
    Calls OpenAI or Anthropic API to generate a grounded answer using the
    closest FAQs as context (simple RAG-lite pattern). Falls back gracefully
    if no key is configured or the call fails.
    """
    context = "\n".join([f"- Q: {c['question']}\n  A: {c['answer']}" for c, _ in context_faqs])

    prompt = (
        "You are a helpful customer support assistant. Use the reference FAQs below "
        "to answer the user's question as accurately and concisely as possible. "
        "If the FAQs don't cover it, politely say you'll escalate to a human agent.\n\n"
        f"Reference FAQs:\n{context}\n\n"
        f"User question: {user_text}\n"
        "Answer:"
    )

    try:
        if ANTHROPIC_API_KEY:
            import anthropic
            client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
            resp = client.messages.create(
                model="claude-3-5-haiku-20241022",
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.content[0].text.strip()

        elif OPENAI_API_KEY:
            from openai import OpenAI
            client = OpenAI(api_key=OPENAI_API_KEY)
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
            )
            return resp.choices[0].message.content.strip()

    except Exception as e:
        print(f"[warning] LLM fallback failed ({e}); using rule/NLP fallback instead.")

    return None


# ---------------------------------------------------------------------------
# 6. MAIN CHAT LOOP
# ---------------------------------------------------------------------------
def get_bot_response(user_text: str, faq_engine: FAQEngine) -> str:
    # Step 1: rule-based fast path
    intent, response = match_rule_intent(user_text)
    if intent:
        return response

    # Step 2: NLP-based FAQ intent matching
    best_faq, score, top_matches = faq_engine.find_best_match(user_text)

    if score >= CONFIDENCE_THRESHOLD:
        return best_faq["answer"]

    # Step 3: optional LLM fallback (only triggers if a key is configured)
    if OPENAI_API_KEY or ANTHROPIC_API_KEY:
        llm_answer = llm_fallback_response(user_text, top_matches)
        if llm_answer:
            return llm_answer

    # Step 4: final fallback
    return ("I'm not fully sure about that yet. Could you rephrase your question, "
            "or ask about orders, returns, refunds, payments, shipping, or account help?")


def main():
    print(f"=== {BOT_NAME} (Prototype) ===")
    print("Type 'exit' or 'quit' to end the chat.\n")

    faq_engine = FAQEngine(FAQ_FILE)

    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye!")
            break

        if not user_text:
            continue

        response = get_bot_response(user_text, faq_engine)
        print(f"Bot: {response}")

        if clean_text(user_text) in RULE_INTENTS["goodbye"]["patterns"]:
            break


if __name__ == "__main__":
    main()

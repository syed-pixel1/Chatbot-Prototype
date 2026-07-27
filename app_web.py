"""
Hosted Demo (Web UI) for the Prototype Chatbot
------------------------------------------------
Run:
    streamlit run app_web.py

This reuses the exact same core logic from chatbot.py (FAQEngine, rules,
optional LLM fallback) so the "brain" of the bot is identical between the
terminal script and the web demo.
"""

import os
os.environ["STREAMLIT_SERVER_FILE_WATCHER_TYPE"] = "none"

import streamlit as st
from chatbot import FAQEngine, get_bot_response, BOT_NAME, FAQ_FILE

st.set_page_config(page_title=BOT_NAME, page_icon="🤖")
st.title(f"🤖 {BOT_NAME} — Prototype FAQ Chatbot")
st.caption("Rules + NLP (TF-IDF) hybrid intent matching, with optional LLM fallback.")

# Cache the FAQ engine so it isn't rebuilt on every message
@st.cache_resource
def load_engine():
    return FAQEngine(FAQ_FILE)

faq_engine = load_engine()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": f"Hi! I'm {BOT_NAME}. Ask me about orders, returns, refunds, payments, shipping, or your account."}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Type your question here...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    reply = get_bot_response(user_input, faq_engine)

    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)

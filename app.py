import re

import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

MODEL_DIR = "agroassist_model"

st.set_page_config(page_title="AgroAssist Chatbot", page_icon="🌱", layout="centered")


@st.cache_resource
def load_assets():
    tfidf = joblib.load(f"{MODEL_DIR}/tfidf_vectorizer.pkl")
    stop_words = joblib.load(f"{MODEL_DIR}/stop_words.pkl")
    df = pd.read_csv(f"{MODEL_DIR}/AgroQA_Cleaned.csv")
    df["Processed_Question"] = df["Processed_Question"].fillna("").astype(str)
    matrix = tfidf.transform(df["Processed_Question"])
    return tfidf, stop_words, df, matrix


tfidf, stop_words, df, tfidf_matrix = load_assets()


def preprocess_text(text):

    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return " ".join(w for w in text.split() if w not in stop_words)


def get_answer(question, crop, threshold):
    processed = preprocess_text(question)
    if not processed.strip():
        return "Please enter a meaningful agricultural question.", 0.0, "No match"

    if crop == "All Categories":
        indices = df.index.tolist()
    else:
        indices = df.index[df["Crop"] == crop].tolist()
    if not indices:
        return "No records exist for that category. Please choose another.", 0.0, "No match"

    scores = cosine_similarity(tfidf.transform([processed]), tfidf_matrix[indices]).flatten()
    pos = int(scores.argmax())
    score = float(scores[pos])

    if score < threshold:
        return ("Sorry, I could not find a sufficiently relevant answer. Please rephrase "
                "your question or contact an agricultural expert."), score, "No confident match"

    row = df.loc[indices[pos]]
    return str(row["Answer"]), score, str(row["Crop"]).title()


def set_feedback(msg_id, value):
    for m in st.session_state.messages:
        if m["id"] == msg_id:
            m["feedback"] = value


# ---------- Session state ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "next_id" not in st.session_state:
    st.session_state.next_id = 0

# ---------- Header ----------
st.title("🌱 AgroAssist")
st.subheader("Agricultural Customer Support Assistant")
st.write("Welcome! Ask questions about maize, beans, cassava and general agriculture.")

# ---------- Sidebar ----------
st.sidebar.title("AgroAssist Settings")
crop_options = ["All Categories"] + sorted(df["Crop"].unique().tolist())
crop = st.sidebar.selectbox("Select agricultural category", crop_options)
threshold = st.sidebar.slider("Confidence threshold", 0.0, 1.0, 0.20, 0.05)
st.sidebar.info("AgroAssist uses NLP and TF-IDF similarity matching to retrieve answers from its agricultural dataset.")
st.sidebar.divider()

helpful = sum(1 for m in st.session_state.messages if m.get("feedback") == "Helpful")
not_helpful = sum(1 for m in st.session_state.messages if m.get("feedback") == "Not helpful")
st.sidebar.metric("Dataset records", len(df))
c1, c2 = st.sidebar.columns(2)
c1.metric("👍 Helpful", helpful)
c2.metric("👎 Not helpful", not_helpful)

if st.sidebar.button("Clear conversation"):
    st.session_state.messages = []
    st.rerun()

# ---------- Handle new question ----------
question = st.chat_input("Ask your agricultural question...")
if question:
    answer, score, category = get_answer(question, crop, threshold)
    st.session_state.messages.append({"id": st.session_state.next_id, "role": "user", "content": question})
    st.session_state.messages.append({
        "id": st.session_state.next_id + 1, "role": "assistant", "content": answer,
        "caption": f"Similarity score: {score:.2%} | Category: {category}", "feedback": None,
    })
    st.session_state.next_id += 2

# ---------- Render conversation ----------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            st.caption(m["caption"])
            if m["feedback"] is None:
                b1, b2, _ = st.columns([1, 1, 3])
                b1.button("👍 Helpful", key=f"y{m['id']}", on_click=set_feedback, args=(m["id"], "Helpful"))
                b2.button("👎 Not helpful", key=f"n{m['id']}", on_click=set_feedback, args=(m["id"], "Not helpful"))
            else:
                st.caption(f"Feedback recorded: {m['feedback']}. Thank you!")

st.divider()
st.caption("AgroAssist | AI-powered agricultural customer support")

import streamlit as st
import pandas as pd
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

# Modern Dark Theme CSS
st.markdown("""
<style>
body {
    background-color: #0d1117;
    color: white;
}
.search-box input {
    background: rgba(255,255,255,0.05) !important;
    border-radius: 20px !important;
    padding: 14px !important;
    border: 1px solid rgba(255,255,255,0.2) !important;
    color: white !important;
}
.result-card {
    background: rgba(255,255,255,0.05);
    padding: 20px;
    border-radius: 18px;
    margin-bottom: 18px;
    backdrop-filter: blur(8px);
    transition: 0.3s ease;
}
.result-card:hover {
    background: rgba(255,255,255,0.1);
    transform: scale(1.01);
}
.highlight {
    background-color: #ffd54f;
    color: black;
    padding: 2px 4px;
    border-radius: 4px;
}
</style>
""", unsafe_allow_html=True)


# Preprocessing
def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    return text


# Load & Prepare JSON Data
@st.cache_data
def load_data():

    with open("news.article.json", "r", encoding="utf-8") as f:
        json_data = json.load(f)

    # Convert to DataFrame
    if isinstance(json_data, list):
        df = pd.DataFrame(json_data)
    else:
        df = pd.DataFrame([json_data])

    # detect article text column
    possible_cols = ["articleBody", "content", "text", "body"]

    text_col = None
    for col in possible_cols:
        if col in df.columns:
            text_col = col
            break

    if text_col is None:
        text_col = df.columns[-1]

    df[text_col] = df[text_col].astype(str)

    # clean non-ascii
    def clean_non_ascii(t):
        return t.encode("ascii", "ignore").decode()

    df[text_col] = df[text_col].apply(clean_non_ascii)

    # TF-IDF vectorization
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(df[text_col])

    return df, vectorizer, tfidf_matrix, text_col


df, vectorizer, tfidf_matrix, text_col = load_data()


# Search & Highlight
def highlight_keywords(text, keywords):
    pattern = re.compile(r"(" + "|".join(keywords) + r")", re.IGNORECASE)
    return pattern.sub(r"<span class='highlight'>\1</span>", text)


def search_articles(query, top_n=5):
    query_clean = clean_text(query)
    query_vec = vectorizer.transform([query_clean])
    scores = cosine_similarity(query_vec, tfidf_matrix)[0]

    top_indices = scores.argsort()[::-1][:top_n]

    results = []
    keywords = query_clean.split()

    for idx in top_indices:
        article_text = df.iloc[idx][text_col]
        highlighted = highlight_keywords(article_text, keywords)
        results.append((scores[idx], highlighted, df.iloc[idx]))

    return results


# UI

st.title("📰 News Article Information Retrieval Engine")

query = st.text_input(
    "Search",
    placeholder="Search anything…",
)

top_n = st.slider("Number of Results", 1, 10, 5)

st.markdown("<br>", unsafe_allow_html=True)


# Show Result
if query:
    results = search_articles(query, top_n)
    st.markdown("## ⭐ Top Search Results")
    st.markdown("<br>", unsafe_allow_html=True)

    for score, text, row in results:

        link = row.get("source", "")
        if not isinstance(link, str):
            link = ""

        st.markdown(
            f"""
            <div class='result-card'>
                <p><b>Title:</b> {row.get('title', 'No Title')}</p>
                <p><b>Similarity:</b> {round(score, 4)}</p>
                <p>{text[:600]}...</p>
                <br>
                <a href="{link}" target="_blank" style="
                    color:#58a6ff;
                    text-decoration:none;
                    font-weight:bold;
                ">
                    🔗 Read Full Article →
                </a>
            </div>
            """,
            unsafe_allow_html=True
        )

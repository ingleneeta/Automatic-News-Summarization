
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import re
import nltk

from nltk.corpus import reuters
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from wordcloud import WordCloud

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Automatic News Summarization",
    page_icon="📰",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.title("📰 Automatic News Summarization System")

st.markdown(
    "### Summarize lengthy news articles using NLP and TextRank"
)

st.markdown("---")

# ---------------- SUMMARIZATION FUNCTION ----------------

def generate_summary(text, num_sentences=3):

    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    sentences = [
        sentence.strip()
        for sentence in sentences
        if len(sentence.split()) >= 4
    ]

    if len(sentences) == 0:
        return "No sufficient text available."

    if len(sentences) <= num_sentences:
        return " ".join(sentences)

    vectorizer = TfidfVectorizer(stop_words="english")

    try:
        tfidf_matrix = vectorizer.fit_transform(sentences)
    except ValueError:
        return " ".join(sentences[:num_sentences])

    similarity_matrix = cosine_similarity(tfidf_matrix)

    graph = nx.from_numpy_array(similarity_matrix)

    scores = nx.pagerank(graph)

    ranked_sentences = sorted(
        ((scores[i], i) for i in range(len(sentences))),
        reverse=True
    )

    selected_indices = sorted(
        [index for score, index in ranked_sentences[:num_sentences]]
    )

    summary = " ".join(
        [sentences[i] for i in selected_indices]
    )

    return summary


# ---------------- USER INPUT ----------------

st.subheader("✍️ Enter Your News Article")

user_article = st.text_area(
    "Paste your news article below:",
    height=250,
    placeholder="Paste your complete news article here..."
)

num_sentences = st.slider(
    "Select number of sentences for summary",
    min_value=1,
    max_value=10,
    value=3
)

if st.button("🚀 Generate Summary", type="primary"):

    if user_article.strip():

        with st.spinner("Generating your news summary..."):

            user_summary = generate_summary(
                user_article,
                num_sentences
            )

        original_words = len(user_article.split())
        summary_words = len(user_summary.split())

        compression = (
            summary_words / original_words * 100
            if original_words else 0
        )

        reduction = 100 - compression

        st.success("Summary generated successfully!")

        st.subheader("📄 Original News Article")
        st.write(user_article)

        st.subheader("📝 Generated News Summary")
        st.info(user_summary)

        st.subheader("📊 Summarization Results")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Original Words", original_words)
        col2.metric("Summary Words", summary_words)
        col3.metric("Compression Ratio", f"{compression:.2f}%")
        col4.metric("Text Reduction", f"{reduction:.2f}%")

        # Word count comparison chart
        chart_data = pd.DataFrame({
            "Type": ["Original Article", "Summary"],
            "Words": [original_words, summary_words]
        })

        st.bar_chart(
            chart_data,
            x="Type",
            y="Words"
        )

        # Download summary
        st.download_button(
            label="⬇️ Download Summary",
            data=user_summary,
            file_name="News_Summary.txt",
            mime="text/plain"
        )

    else:
        st.warning("Please enter a news article first.")


# ---------------- REUTERS DATASET ANALYSIS ----------------

st.markdown("---")

with st.expander("📊 Reuters Dataset Analysis"):

    st.write(
        "Explore news categories and article statistics "
        "from the NLTK Reuters dataset."
    )

    if st.button("Load Reuters Dataset"):

        with st.spinner("Downloading and loading Reuters dataset..."):

            nltk.download("reuters", quiet=True)

            try:
                news_ids = reuters.fileids()

                data = []

                for news_id in news_ids:
                    article = reuters.raw(news_id)
                    categories = reuters.categories(news_id)

                    if len(article.strip()) > 100:
                        data.append({
                            "Article_ID": news_id,
                            "Category": categories[0]
                            if categories else "Unknown",
                            "Article": article,
                            "Word_Count": len(article.split())
                        })

                df = pd.DataFrame(data)

                st.session_state["reuters_df"] = df

            except Exception as e:
                st.error(f"Dataset loading failed: {e}")

    if "reuters_df" in st.session_state:

        df = st.session_state["reuters_df"]

        st.success("Reuters Dataset Loaded Successfully!")

        st.write("Total News Articles:", len(df))

        st.write("Dataset Shape:", df.shape)

        st.subheader("First Five News Articles")
        st.dataframe(df.head())

        st.subheader("Top 10 News Categories")

        top_categories = df["Category"].value_counts().head(10)

        fig, ax = plt.subplots(figsize=(10, 5))

        sns.barplot(
            x=top_categories.values,
            y=top_categories.index,
            ax=ax
        )

        ax.set_title("Top 10 News Categories")
        ax.set_xlabel("Number of Articles")
        ax.set_ylabel("Category")

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Distribution of Article Length")

        fig, ax = plt.subplots(figsize=(10, 5))

        sns.histplot(
            df["Word_Count"],
            bins=30,
            kde=True,
            ax=ax
        )

        ax.set_title("Distribution of News Article Length")
        ax.set_xlabel("Number of Words")

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Most Frequently Used Words")

        all_text = " ".join(df["Article"].head(500))

        wordcloud = WordCloud(
            width=1200,
            height=600,
            background_color="white",
            max_words=100
        ).generate(all_text)

        fig, ax = plt.subplots(figsize=(12, 6))

        ax.imshow(wordcloud, interpolation="bilinear")
        ax.axis("off")
        ax.set_title("News Word Cloud")

        st.pyplot(fig)
        plt.close(fig)

        st.download_button(
            "Download Reuters Dataset Results",
            data=df.to_csv(index=False),
            file_name="News_Summarization_Results.csv",
            mime="text/csv"
        )

# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    "**Automatic News Summarization System** | "
    "Developed using Python, NLP, TF-IDF and TextRank"
)

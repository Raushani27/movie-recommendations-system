
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬"
)

df = pd.read_csv("cleaned_movies.csv")

df["clean_text"] = df["clean_text"].fillna("")
df["title"] = df["title"].fillna("")

tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

tfidf_matrix = tfidf.fit_transform(df["clean_text"])

similarity_matrix = cosine_similarity(tfidf_matrix)

def recommend(item_name, top_n=5):

    matches = df[df["title"].str.lower() == item_name.lower()]

    if matches.empty:
        return []

    movie_index = matches.index[0]

    similarity_scores = list(
        enumerate(similarity_matrix[movie_index])
    )

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    similarity_scores = similarity_scores[1:top_n + 1]

    recommendations = []

    for i in similarity_scores:
        recommendations.append(df.iloc[i[0]]["title"])

    return recommendations


st.title("🎬 Movie Recommendation System")

st.write(
    "Select your favourite movie and discover similar movies."
)

movie_list = sorted(df["title"].dropna().unique())

selected_movie = st.selectbox(
    "Select a Movie:",
    movie_list
)

if st.button("Get Recommendations"):

    recommendations = recommend(selected_movie)

    if recommendations:

        st.subheader("Recommended Movies")

        for i, movie in enumerate(recommendations, 1):
            st.write(f"{i}. 🎥 {movie}")

    else:
        st.warning("No recommendations found.")

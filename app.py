
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬"
)

@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_movies.csv")
    df["title"] = df["title"].fillna("")
    df["clean_text"] = df["clean_text"].fillna("")
    return df

@st.cache_resource
def create_similarity_matrix(text_data):
    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2)
    )
    tfidf_matrix = tfidf.fit_transform(text_data)
    return cosine_similarity(tfidf_matrix)

df = load_data()
similarity_matrix = create_similarity_matrix(
    df["clean_text"].tolist()
)

def recommend(item_name, top_n=5):
    matches = df.index[
        df["title"].str.lower() == item_name.lower()
    ]

    if len(matches) == 0:
        return []

    movie_index = matches[0]

    scores = list(
        enumerate(similarity_matrix[movie_index])
    )

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = []

    for index, score in scores:
        if index != movie_index:
            recommendations.append(df.iloc[index]["title"])

        if len(recommendations) == top_n:
            break

    return recommendations

st.title("🎬 Movie Recommendation System")

st.write(
    "Discover movies similar to your favourite movie "
    "using content-based filtering."
)

movie_list = sorted(
    df[df["title"] != ""]["title"].unique()
)

selected_movie = st.selectbox(
    "Select a Movie",
    movie_list
)

if st.button("Get Recommendations"):
    results = recommend(selected_movie)

    st.subheader("Recommended Movies")

    if results:
        for i, movie in enumerate(results, 1):
            st.write(f"**{i}.** 🎥 {movie}")
    else:
        st.warning("No recommendations found.")

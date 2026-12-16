
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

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
        print("Movie not found!")
        return

    movie_index = matches.index[0]

    similarity_scores = list(enumerate(similarity_matrix[movie_index]))

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    similarity_scores = similarity_scores[1:top_n + 1]

    recommended_movies = []

    for i in similarity_scores:
        recommended_movies.append(df.iloc[i[0]]["title"])

    return recommended_movies


print("Recommendations for Avatar:")
print(recommend("Avatar"))

print("\nRecommendations for Titanic:")
print(recommend("Titanic"))

print("\nRecommendations for The Dark Knight:")
print(recommend("The Dark Knight"))


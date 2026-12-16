
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("cleaned_movies.csv")

df["clean_text"] = df["clean_text"].fillna("")

tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

tfidf_matrix = tfidf.fit_transform(df["clean_text"])

similarity_matrix = cosine_similarity(tfidf_matrix)

print("Cosine Similarity Computation Completed!")

print("\nSimilarity Matrix Shape:")
print(similarity_matrix.shape)

print("\nSimilarity Scores of First Movie:")
print(similarity_matrix[0])

print("\nFirst 5x5 Similarity Matrix:")
print(similarity_matrix[:5, :5])

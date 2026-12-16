
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv("cleaned_movies.csv")

df["clean_text"] = df["clean_text"].fillna("")

tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

tfidf_matrix = tfidf.fit_transform(df["clean_text"])

print("TF-IDF Vectorization Completed!")

print("\nTF-IDF Matrix Shape:")
print(tfidf_matrix.shape)

print("\nTotal Movies:")
print(len(df))

print("\nTotal Features:")
print(len(tfidf.get_feature_names_out()))

print("\nSample TF-IDF Features:")
print(tfidf.get_feature_names_out()[:20])

print("\nSample TF-IDF Matrix:")
print(tfidf_matrix[:5].toarray())

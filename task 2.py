
import pandas as pd
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

df = pd.read_csv("tmdb_5000_movies.csv")

df["overview"] = df["overview"].fillna("")

stop_words = set(ENGLISH_STOP_WORDS)

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

df["clean_text"] = df["overview"].apply(clean_text)

print("Original Text:")
print(df["overview"].head())

print("\nCleaned Text:")
print(df["clean_text"].head())

print("\nMissing Values:")
print(df["clean_text"].isnull().sum())

df.to_csv("cleaned_movies.csv", index=False)

print("\nCleaned dataset saved successfully!")

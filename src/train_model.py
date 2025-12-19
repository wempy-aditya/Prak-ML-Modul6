import pandas as pd
import joblib
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from sklearn.neighbors import NearestNeighbors

def extract_year_from_title(title: str) -> str:
    """Extract year from title like 'Movie (1999)' -> '1999'"""
    match = re.search(r"\((\d{4})\)", str(title))
    return match.group(1) if match else ""

def remove_year_from_title(title: str) -> str:
    """Remove year for display purposes only"""
    return re.sub(r"\(\d{4}\)", "", str(title)).strip()

def to_norm(s: str) -> str:
    """Normalize string but keep year info: 'Toy Story (1995)' -> 'toystory1995'"""
    # Extract year first
    year = extract_year_from_title(s)
    # Remove year from title
    title_no_year = re.sub(r"\(\d{4}\)", "", str(s)).strip()
    # Normalize: lowercase, remove spaces
    normalized = re.sub(r"\s+", "", title_no_year.lower().strip())
    # Append year to make it unique
    return normalized + year

print("Loading data...")
movies = pd.read_csv("movies.csv")
ratings = pd.read_csv("ratings.csv")

df = pd.merge(movies, ratings, on="movieId")
df = df.drop(columns=["timestamp", "userId", "rating"], errors="ignore")
df.drop_duplicates(subset=["movieId"], inplace=True)

# Keep original title with year for feature extraction
df["title_original"] = df["title"]  # Keep original with year
df["title_display"] = df["title"].apply(remove_year_from_title)  # For display only
df["genre"] = df["genres"].apply(lambda x: str(x).split("|"))
df = df.drop(columns=["genres"], errors="ignore")
df["title_norm"] = df["title_original"].apply(to_norm)

print("Training TF-IDF for titles...")
tfidf_title = TfidfVectorizer()
# Use original title (with year) to distinguish remakes
x_title = tfidf_title.fit_transform(df["title_original"])

print("Training TF-IDF for genres...")
tfidf_genre = TfidfVectorizer()
x_genre = tfidf_genre.fit_transform(df["genre"].apply(lambda xs: " ".join(xs)))

print("Combining features...")
x = hstack([x_title, x_genre])

print("Training Nearest Neighbors model...")
nn = NearestNeighbors(metric='cosine', algorithm='brute', n_neighbors=20)
nn.fit(x)

print("Saving models...")
joblib.dump(tfidf_title, "tfidf_title.pkl")
joblib.dump(tfidf_genre, "tfidf_genre.pkl")
joblib.dump(nn, "nn_model.pkl")

# Save titles_index.csv untuk konsistensi urutan data
print("Saving titles index...")
titles_index = pd.DataFrame({
    "training_index": range(len(df)),
    "movieId": df["movieId"].values,
    "title": df["title_original"].values  # Save original title with year
})
titles_index.to_csv("titles_index.csv", index=False)

print("Done! Models saved:")
print("  - tfidf_title.pkl")
print("  - tfidf_genre.pkl")
print("  - nn_model.pkl")
print("  - titles_index.csv")
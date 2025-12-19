import pandas as pd
import joblib
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from sklearn.neighbors import NearestNeighbors

def extract_year_from_title(title: str) -> str:
    match = re.search(r"\((\d{4})\)", str(title))
    return match.group(1) if match else ""

def remove_year_from_title(title: str) -> str:
    return re.sub(r"\(\d{4}\)", "", str(title)).strip() 

def to_norm(s: str) -> str:
    year = extract_year_from_title(s)
    title_no_year = re.sub(r"\(\d{4}\)", "", str(s)).strip()
    normalized = re.sub(r"\s+", "", title_no_year.lower().strip())
    return normalized + year

# Load data
movies = pd.read_csv("movies.csv")
ratings = pd.read_csv("ratings.csv")

df = pd.merge(movies, ratings, on="movieId")
df = df.drop(columns=["timestamp", "userId", "rating"], errors="ignore")
df.drop_duplicates(subset=["movieId"], inplace=True)

df["title_original"] = df["title"]
df["title_display"] = df["title"].apply(remove_year_from_title)
df["genre"] = df["genres"].apply(lambda x: str(x).split("|"))
df = df.drop(columns=["genres"], errors="ignore")
df["title_norm"] = df["title_original"].apply(to_norm)

# Load models
tfidf_title = joblib.load("tfidf_title.pkl")
tfidf_genre = joblib.load("tfidf_genre.pkl")
nn = joblib.load("nn_model.pkl")
idx_map = pd.read_csv("titles_index.csv")
idx_map = idx_map.drop_duplicates(subset=["movieId"]).sort_values("training_index")

df = idx_map[["movieId"]].merge(df, on="movieId", how="left", sort=False)

x_title = tfidf_title.transform(df["title_original"])
x_genre = tfidf_genre.transform(df["genre"].apply(lambda xs: " ".join(xs)))
x = hstack([x_title, x_genre])

norm_to_index = {t: i for i, t in enumerate(df["title_norm"].values)}

# Test dengan "Toy Story (1995)"
test_movie = "Toy Story (1995)"
query_norm = to_norm(test_movie)
idx = norm_to_index[query_norm]

print(f"Testing recommendations for: {test_movie}")
print(f"Normalized: {query_norm}")
print(f"Index: {idx}\n")

distances, indices = nn.kneighbors(x[idx], n_neighbors=10)

print("Top 10 nearest neighbors:")
for i, (dist, idx_i) in enumerate(zip(distances[0], indices[0])):
    title = df["title_original"].iloc[idx_i]
    genre = ", ".join(df["genre"].iloc[idx_i])
    similarity = 1.0 - float(dist)
    print(f"{i+1}. {title}")
    print(f"   Similarity: {similarity:.4f}, Distance: {dist:.4f}")
    print(f"   Genre: {genre}\n")

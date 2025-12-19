import streamlit as st
import pandas as pd
import joblib
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from sklearn.neighbors import NearestNeighbors
from difflib import get_close_matches


st.set_page_config(page_title="Content-Based Movie Recommender", layout="wide")

# Helpers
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

# load_data & load_model
#
@st.cache_resource(show_spinner=True)
def load_data_and_model():
    movies = pd.read_csv("movies.csv")
    ratings = pd.read_csv("ratings.csv")

    df = pd.merge(movies, ratings, on="movieId")
    # buang kolom tidak dipakai, IAPI simpan movieId
    df = df.drop(columns=["timestamp", "userId", "rating"], errors="ignore")

    # satu baris per film biar konsisten
    df.drop_duplicates(subset=["movieId"], inplace=True)

    # Preprocessing sama seperti training
    # PENTING: Simpan title asli (dengan tahun) untuk feature extraction
    df["title_original"] = df["title"]  # Keep original with year
    df["title_display"] = df["title"].apply(remove_year_from_title)  # For display only
    df["genre"] = df["genres"].apply(lambda x: str(x).split("|"))
    df = df.drop(columns=["genres"], errors="ignore")
    # Normalize dengan tahun untuk membedakan remake
    df["title_norm"] = df["title_original"].apply(to_norm)

    tfidf_title = joblib.load("tfidf_title.pkl")
    tfidf_genre = joblib.load("tfidf_genre.pkl")
    nn = joblib.load("nn_model.pkl")
    idx_map = pd.read_csv("titles_index.csv")  # cols: training_index, movieId, title
    idx_map = idx_map.drop_duplicates(subset=["movieId"]).sort_values("training_index")

    # re-order df agar PERSIS seperti saat training
    df = idx_map[["movieId"]].merge(df, on="movieId", how="left", sort=False)

    # Use original title (with year) for TF-IDF to distinguish remakes
    x_title = tfidf_title.transform(df["title_original"])
    x_genre = tfidf_genre.transform(df["genre"].apply(lambda xs: " ".join(xs)))
    x = hstack([x_title, x_genre])

    # sanity check
    try:
        n_fit = getattr(nn, "_fit_X", None).shape[0]
        if n_fit != x.shape[0]:
            st.error(
                f"Model/data mismatch: model rows={n_fit}, current rows={x.shape[0]}. "
                "Pastikan titles_index.csv dibuat dari df yang sama saat fit."
            )
    except Exception:
        pass

    # mapping judul_norm -> index
    norm_to_index = {t: i for i, t in enumerate(df["title_norm"].values)}

    return df, x, nn, norm_to_index

df, x, nn, norm_to_index = load_data_and_model()

def recommend_movies(movie_title: str, num_recommendations: int = 5):
    query_norm = to_norm(movie_title)

    if query_norm not in norm_to_index:
        # saran judul mirip
        candidates = list(norm_to_index.keys())
        suggestions = get_close_matches(query_norm, candidates, n=5, cutoff=0.6)
        return [], (
            "Film tidak ditemukan. Mungkin maksud Anda: "
            + ", ".join([df["title"].iloc[norm_to_index[s]] for s in suggestions])
            if suggestions else "Film tidak ditemukan dalam dataset."
        )

    idx = norm_to_index[query_norm]
    # Ambil lebih banyak neighbors untuk filtering
    k = min(num_recommendations + 100, x.shape[0])
    distances, indices = nn.kneighbors(x[idx], n_neighbors=k)

    recs = []
    seen_titles_norm = {query_norm}  # Track normalized titles untuk dedup yang lebih baik
    
    for dist, i in zip(distances[0], indices[0]):
        title_i = df["title_display"].iloc[i]  # Use display title (without year)
        title_i_original = df["title_original"].iloc[i]  # Keep original for reference
        title_i_norm = df["title_norm"].iloc[i]
        genre_i = ", ".join(df["genre"].iloc[i])
        
        # Skip film yang sama (berdasarkan normalized title)
        if title_i_norm in seen_titles_norm:
            continue
            
        # Konversi cosine distance ke similarity
        # NearestNeighbors dengan metric='cosine' mengembalikan jarak cosine (0 = identik, 2 = berlawanan)
        # Similarity = 1 - distance
        similarity = 1.0 - float(dist)
        
        recs.append((title_i, similarity, genre_i))
        seen_titles_norm.add(title_i_norm)
        
        if len(recs) >= num_recommendations:
            break

    if not recs:
        return [], "Tidak ada rekomendasi yang ditemukan."
    return recs, ""

st.title("Content-Based Movie Recommendation")

st.subheader(f"Daftar Film Tersedia ({df['title_original'].nunique()})")
with st.expander("Lihat semua judul"):
    st.caption("Daftar ini hanya untuk referensi - ketik judul di kotak pencarian di bawah.")
    st.dataframe(
        pd.DataFrame({"Title": sorted(df["title_original"].unique())}),
        use_container_width=True,
        hide_index=True
    )

movie_input = st.text_input("Judul film:")
num_recommendations = st.number_input("Jumlah rekomendasi:", min_value=1, max_value=20, value=5, step=1)

if movie_input:
    recs, msg = recommend_movies(movie_input, num_recommendations)
    if msg and "film tidak ditemukan" in msg.lower():
        st.warning(msg)
    elif recs:
        st.subheader(f"Rekomendasi untuk '{remove_year_from_title(movie_input)}':")
        for i, (title, sim, genre) in enumerate(recs, start=1):
            st.write(f"{i}. **{title}** - Similarity: {sim:.3f}")
            st.caption(f"   📁 Genre: {genre}")
    if msg and "Tidak ada rekomendasi" in msg:
        st.info(msg)
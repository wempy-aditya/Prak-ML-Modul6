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

# Test quick
if __name__ == "__main__":
    test_title = "Toy Story (1995)"
    print(f"Original: {test_title}")
    print(f"Normalized: {to_norm(test_title)}")
    print(f"Year: {extract_year_from_title(test_title)}")
    print(f"Display: {remove_year_from_title(test_title)}")

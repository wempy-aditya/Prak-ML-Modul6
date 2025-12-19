import pandas as pd
import re

def remove_year_from_title(title: str) -> str:
    return re.sub(r"\(\d{4}\)", "", str(title)).strip()

df = pd.read_csv('movies.csv')
df['title_clean'] = df['title'].apply(remove_year_from_title)

print("Duplicate titles (after removing year):")
dups = df[df.duplicated(subset=['title_clean'], keep=False)].sort_values('title_clean')
print(dups[['movieId', 'title', 'genres']])
print(f"\nTotal duplicates: {len(dups)}")

import streamlit as st
import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Load data
base_path = os.path.dirname(__file__)

csv_path = os.path.join(
    base_path,
    "..",
    "01_Data_Scraping",
    "movies_raw.csv"
)

df = pd.read_csv(csv_path)


# Fill missing values
text_columns = ["overview", "genres", "keywords", "cast", "director"]

for col in text_columns:
    df[col] = df[col].fillna("")


# Create tags
df["tags"] = (
    df["overview"] + " " +
    df["genres"] + " " +
    df["keywords"] + " " +
    df["cast"] + " " +
    df["director"]
)


# TF-IDF
tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

vectors = tfidf.fit_transform(df["tags"])

similarity = cosine_similarity(vectors)


# Recommendation function
def recommend(movie):

    movie_index = df[df["title"] == movie].index[0]

    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommendations = []

    for i in movies_list:

        recommendations.append({

            "Movie": df.iloc[i[0]].title,
            "Poster": df.iloc[i[0]].poster_path,
            "Score": round(i[1],3)

        })

    return recommendations


# UI
st.title("🎬 Movie Recommendation System")

st.write("Select a movie and get recommendations")


selected_movie = st.selectbox(
    "Choose a movie:",
    sorted(df["title"].unique())
)


if st.button("Recommend"):

    movies = recommend(selected_movie)

    st.subheader("Recommended Movies")

    for movie in movies:

        st.write(
            f"### {movie['Movie']}"
        )

        st.image(
            movie["Poster"],
            width=200
        )

        st.write(
            f"Similarity Score: {movie['Score']}"
        )

        st.write("---")

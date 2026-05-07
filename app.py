from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import streamlit as st
import pickle

movies = pickle.load(open('models/movies.pkl', 'rb'))

tfidf = TfidfVectorizer(max_features=5000, stop_words='english')

vectors = tfidf.fit_transform(movies['tags']).toarray()

similarity = cosine_similarity(vectors)


def recommend(movie):
    movie_index = movies[movies['title'] == movie].index[0]
    distances = similarity[movie_index]

    movies_list = sorted(list(enumerate(distances)),
                         reverse=True,
                         key=lambda x: x[1])[1:6]

    recommended_movies = []

    for i in movies_list:
        recommended_movies.append(movies.iloc[i[0]].title)

    return recommended_movies


st.title('🎬 Movie Recommender System')

selected_movie = st.selectbox(
    "Choose a movie",
    movies['title'].values
)

if st.button('Recommend'):
    recommendations = recommend(selected_movie)

    for movie in recommendations:
        st.write(movie)

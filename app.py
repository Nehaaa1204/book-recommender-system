import pickle
import numpy as np
import streamlit as st

# Page Config
st.set_page_config(page_title="Book Recommender", layout="wide")

# Custom CSS for spacing and responsiveness
st.markdown("""
    <style>
        .block-container {
            padding: 2rem 2rem 2rem 2rem;
        }
        .stSelectbox label {
            font-weight: bold;
            font-size: 1.1rem;
        }
        .recommendation-title {
            font-size: 1.3rem;
            font-weight: bold;
            margin-bottom: 1rem;
        }
        @media (max-width: 768px) {
            .stColumns {
                display: block;
            }
        }
    </style>
""", unsafe_allow_html=True)

st.header("📚 Book Recommender System")

# Load the model and data
model = pickle.load(open('artifacts/model.pkl', 'rb'))
books_name = pickle.load(open('artifacts/books_names.pkl', 'rb'))
final_rating = pickle.load(open('artifacts/final_rating.pkl', 'rb'))
book_pivot = pickle.load(open('artifacts/book_pivot.pkl', 'rb'))

def fetch_poster(suggestion):
    book_name = []
    ids_index = []
    poster_url = []

    for book_id in suggestion[0]:
        book_name.append(book_pivot.index[book_id])

    for name in book_name:
        ids = np.where(final_rating['title'] == name)[0]
        if ids.size > 0:
            ids_index.append(ids[0])

    for idx in ids_index:
        url = final_rating.iloc[idx]['img_url']
        poster_url.append(url)

    return poster_url

def recommend_books(book_name):
    book_list = []
    try:
        book_id = np.where(book_pivot.index == book_name)[0][0]
        distance, suggestion = model.kneighbors(book_pivot.iloc[book_id, :].values.reshape(1, -1), n_neighbors=6)

        poster_url = fetch_poster(suggestion)

        for i in range(len(suggestion[0])):
            books = book_pivot.index[suggestion[0][i]]
            book_list.append(books)

        return book_list, poster_url
    except Exception as e:
        st.error(f"Error in recommendation: {e}")
        return None, None

selected_books = st.selectbox(
    "🔍 Search and select a book",
    books_name
)

if st.button('📖 Show Recommendations'):
    recommendation_books, poster_url = recommend_books(selected_books)
    if recommendation_books and poster_url:
        st.markdown("<div class='recommendation-title'>You might also like:</div>", unsafe_allow_html=True)
        cols = st.columns(5)
        for i in range(1, 6):
            with cols[i-1]:
                st.image(poster_url[i], use_column_width=True)
                st.caption(recommendation_books[i])
    else:
        st.warning("No recommendations found.")

import streamlit as st
import pandas as pd
import numpy as np

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="Movie Recommender",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_pickle("new_df.pkl")
    sim = np.load("combined_sim.npy")
    return df, sim

new_df, combined_sim = load_data()
indices = pd.Series(new_df.index, index=new_df['title'])

# -------------------------------------------------
# CUSTOM CSS — CLEAN DARK + RED BORDER POSTERS
# -------------------------------------------------
# -------------------------------------------------
# BEAUTIFUL UI THEME (Red × Black × White)
# -------------------------------------------------
st.markdown("""
<style>

    /* GLOBAL APP STYLE */
    .stApp {
        background-color: #000000 !important;
        font-family: 'Segoe UI', sans-serif;
        color: #ffffff !important;
    }

    /* MAIN TITLE */
    .main-title {
        text-align: center;
        font-size: 44px !important;
        font-weight: 900;
        color: #ffffff;
        margin-bottom: 4px;
        letter-spacing: 2px;
    }

    .subtitle {
        text-align: center;
        font-size: 18px !important;
        color: #f2f2f2;
        margin-bottom: 35px;
    }

    /* SECTION HEADERS */
    .section-header {
        font-size: 32px !important;
        font-weight: 700 !important;
        color: #ffffff !important;
        margin-top: 20px;
        margin-bottom: 20px;
    }

    /* TABS */
    .stTabs [data-baseweb="tab-list"] {
        gap: 40px;
        justify-content: center;
        border-bottom: 1px solid #333;
        padding-bottom: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 20px !important;
        font-weight: 600;
        color: #e0e0e0;
        padding: 10px 18px;
    }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        color: #ffffff !important;
        border-bottom: 3px solid #E50914 !important;
    }

    /* FORM LABELS */
    label, .stSelectbox label, .stSlider label {
        color: #ffffff !important;
        font-size: 18px !important;
        font-weight: 600 !important;
    }

    /* SELECTBOX */
    .stSelectbox > div > div {
        background-color: #141414 !important;
        border: 1px solid #333 !important;
        border-radius: 8px !important;
        color: #ffffff !important;
        font-size: 18px !important;
    }

    /* SLIDER */
    .stSlider > div {
        color: #ffffff !important;
        font-size: 18px !important;
    }

    /* BUTTONS */
    .stButton > button {
        background-color: #E50914 !important;
        color: white !important;
        border-radius: 10px !important;
        padding: 12px 28px !important;
        font-size: 18px !important;
        font-weight: 700 !important;
        border: none !important;
        transition: 0.2s ease;
    }
    .stButton > button:hover {
        filter: brightness(1.25);
        transform: scale(1.02);
    }

    /* MOVIE CARD */
    .movie-card {
        background: #0e0e0e;
        border-radius: 12px;
        padding: 12px;
        margin-bottom: 25px;
        border: 2px solid #1c1c1c;
        transition: 0.25s ease;
    }
    .movie-card:hover {
        border: 2px solid #E50914;
        transform: scale(1.03);
    }

    /* POSTER BOX */
    .poster-box {
        height: 200px;
        border-radius: 12px;
        border: 2px solid #E50914;
        background: linear-gradient(180deg, #1a1a1a, #0b0b0b);
        display:flex;
        align-items:center;
        justify-content:center;
        font-weight: 700;
        color: #ffffff !important;
        font-size: 20px !important;
        text-align: center;
        padding: 10px;
    }

    /* GENRE TEXT */
    .genre-text {
        font-size: 15px !important;
        color: #f1f1f1 !important;
        text-align: center;
        margin-top: 8px;
    }

</style>
""", unsafe_allow_html=True)



# -------------------------------------------------
# REDESIGNED TITLE
# -------------------------------------------------
st.markdown("<div class='main-title'>🎬 HYBRID MOVIE RECOMMENDER</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Powered by BERT + TF-IDF</div>", unsafe_allow_html=True)
#----------------------------
# RECOMMENDER LOGIC
# -------------------------------------------------
mood_to_genre = {
    "happy": ["Comedy", "Family", "Adventure"],
    "sad": ["Drama", "Romance"],
    "excited": ["Action", "Thriller"],
    "scared": ["Horror", "Thriller"],
    "romantic": ["Romance"],
    "calm": ["Animation", "Fantasy", "Family"],
    "angry": ["Action", "Crime", "Thriller"]
}

def recommend_movie(title, n=12):
    idx = indices[title]
    distances = list(enumerate(combined_sim[idx]))
    distances = sorted(distances, key=lambda x: x[1], reverse=True)[1:n+1]
    return [(new_df.iloc[i[0]].title, new_df.iloc[i[0]]['genres_clean']) for i in distances]

def recommend_by_mood(mood, n=12):
    allowed = [g.lower() for g in mood_to_genre[mood]]
    filtered = [idx for idx, genres in enumerate(new_df['genres_clean'])
                if any(g in genres for g in allowed)]
    if not filtered:
        return []
    scores = [(idx, combined_sim[idx][filtered].mean()) for idx in filtered]
    ranked = sorted(scores, key=lambda x: x[1], reverse=True)[:n]
    return [(new_df.iloc[i[0]].title, new_df.iloc[i[0]]['genres_clean']) for i in ranked]

# -------------------------------------------------
# GRID RENDER
# -------------------------------------------------
def render_grid(items, cols_count=4):
    rows = (len(items) + cols_count - 1) // cols_count
    idx = 0
    for _ in range(rows):
        cols = st.columns(cols_count)
        for c in cols:
            if idx < len(items):
                title, genres = items[idx]
                with c:
                    st.markdown(f"""
                        <div class='movie-card'>
                            <div class='poster-box'>{title}</div>
                            <div class='genre-text'>{", ".join(genres)}</div>
                        </div>
                    """, unsafe_allow_html=True)
            idx += 1

# -------------------------------------------------
# TABS (Movie | Mood)
# -------------------------------------------------
tab1, tab2 = st.tabs(["🎞 Recommend by Movie", "😊 Recommend by Mood"])

# -------------------------------------------------
# TAB 1 — MOVIE MODE
# -------------------------------------------------
with tab1:
    st.markdown("### 🎬 Movie-Based Recommendations")
    movie_choice = st.selectbox("Select a Movie:", new_df['title'])
    n = st.slider("Number of Recommendations:", 4, 20, 12, step=4)

    if st.button("Show Movie Recommendations"):
        results = recommend_movie(movie_choice, n)
        st.markdown(f"### Recommended for: **{movie_choice}**")
        render_grid(results, cols_count=4)

# -------------------------------------------------
# TAB 2 — MOOD MODE
# -------------------------------------------------
with tab2:
    st.markdown("### 😊 Mood-Based Recommendations")
    mood_choice = st.selectbox("Select a Mood:", list(mood_to_genre.keys()))
    n = st.slider("Number of Recommendations", 4, 20, 12, step=4)

    if st.button("Show Mood Recommendations"):
        results = recommend_by_mood(mood_choice, n)
        st.markdown(f"### Movies for mood: **{mood_choice.capitalize()}**")
        render_grid(results, cols_count=4)

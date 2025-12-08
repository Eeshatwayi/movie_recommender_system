# movie_recommender_system

Movie Recommender System

A hybrid content-based Movie Recommendation System that uses BERT embeddings, text preprocessing, and similarity scoring to recommend movies based on movie description as well as user mood.
The project also includes a clean Streamlit UI (app.py) for easy interaction.

 Features
 
🔹 1. Movie-Based Recommendation

Preprocessing of movie overview text

BERT-based vector embeddings

Cosine similarity for recommendation

Recommends movies similar to user-selected title

🔹 2. Mood-Based Recommendation

User selects a mood (Happy, Sad, Romantic, Thrilling, etc.)

System recommends movies whose emotion embedding matches the user's mood

Works using BERT semantic matching

🔹 3. Streamlit Web App

Simple and clean UI built using app.py

Dropdown movie selection

Mood selector

Displays top recommended movies on screen

📂 Project Structure
movie_recommender_system/
│
├── movie_recommendation.ipynb   # Main notebook: preprocessing, BERT model, similarity
├── app.py                        # Streamlit UI interface
├── project_files.md              # Project PPT + Video (Google Drive link)
├── README.md                     # Documentation
└── .gitignore                    # Ignoring unnecessary files

 Technical Workflow
1️⃣ Data Preprocessing

2️⃣ Embedding Generation

Using BERT Sentence Transformer to convert movie descriptions into embeddings

3️⃣ Similarity Calculation

Computing cosine similarity matrix

Ranked movie recommendations

4️⃣ Mood-Based Mapping

Predefined moods mapped to semantic embeddings

Nearest-vector matching using BERT

5️⃣ UI Development

Streamlit dashboard

Movie search + Mood dropdown

Real-time results display

▶️ How to Run
1. Install required packages
pip install -r requirements.txt

2. Run the Streamlit app
streamlit run app.py



All supporting project files are available here:
🔗 See project_files.md for Google Drive link
 Technologies Used

Python

Pandas

NumPy

Sentence Transformers (BERT)

Scikit-learn

Streamlit

 Author

Eeshatwayi Annabathuni
Movie Recommendation System (Hybrid – BERT + TF-IDF)

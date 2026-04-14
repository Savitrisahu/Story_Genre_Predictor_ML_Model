import streamlit as st
import joblib
import re
import pandas as pd

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="GenreGenie | AI Story Predictor",
    page_icon="📖",
    layout="centered"
)

# --- CUSTOM CSS FOR BEAUTIFICATION ---
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stTextArea textarea {
        border-radius: 10px;
        border: 2px solid #e0e0e0;
    }
    .prediction-card {
        padding: 20px;
        border-radius: 15px;
        background-color: #ffffff;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        text-align: center;
        border-left: 5px solid #4CAF50;
        margin-top: 20px;
    }
    .genre-text {
        font-size: 28px;
        font-weight: bold;
        color: #1E88E5;
        text-transform: uppercase;
    }
    </style>
    """, unsafe_allow_html=True) # Fixed: changed unsafe_allow_value to unsafe_allow_html

# --- LOGIC: TEXT CLEANING (Keep exactly as notebook) ---
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# --- LOGIC: LOAD MODEL & VECTORIZER ---
@st.cache_resource
def load_assets():
    # Ensure these files are in the same folder as app.py
    model = joblib.load("best_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

model, vectorizer = load_assets()

# --- LOGIC: CLEAR BUTTON HANDLER ---
if 'user_input' not in st.session_state:
    st.session_state.user_input = ""

def clear_text():
    st.session_state.user_input = ""
    # Also clear the widget state specifically
    st.session_state.text_area_input = ""

# --- UI CONTENT ---
st.title("📖 GenreGenie")
st.subheader("Machine Learning (ML) Story Genre Predictor")
st.write("Paste your story summary below, and our model will identify the genre.")

# Text Area connected to session state
user_summary = st.text_area(
    "Enter Story Summary:", 
    height=200, 
    key="text_area_input",
    placeholder="Type or paste your story here...",
    value=st.session_state.user_input
)

# Button Row
col1, col2, _ = st.columns([1, 1, 2])

with col1:
    predict_btn = st.button("🚀 Predict Genre", type="primary", use_container_width=True)

with col2:
    st.button("🗑️ Clear Text", on_click=clear_text, use_container_width=True)

# --- PREDICTION EXECUTION ---
if predict_btn:
    if not user_summary.strip():
        st.error("Please enter a summary before predicting!")
    else:
        with st.spinner("Analyzing themes and keywords..."):
            # Same logic as your notebook
            cleaned = clean_text(user_summary)
            vectorized = vectorizer.transform([cleaned])
            prediction = model.predict(vectorized)[0]
            
            # Display Prediction Card
            st.markdown(f"""
                <div class="prediction-card">
                    <p style="margin-bottom:0; color:#666; font-size:14px;">PREDICTED GENRE</p>
                    <div class="genre-text">{prediction}</div>
                </div>
                """, unsafe_allow_html=True) # Fixed: changed unsafe_allow_value to unsafe_allow_html
            
            # Show Probability Chart
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(vectorized)
                prob_df = pd.DataFrame({
                    'Genre': model.classes_,
                    'Confidence': probs[0]
                }).sort_values(by='Confidence', ascending=False)

                st.write("### 📊 Confidence Analysis")
                st.bar_chart(prob_df.set_index('Genre'))

# --- SIDEBAR INFO ---
st.sidebar.title("About")
st.sidebar.info(
    "This application uses the models trained in the Ultimate Model notebook. "
    "It uses TF-IDF Vectorization and a Multinomial Classifier."
)
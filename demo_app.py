"""
Music Emotion Recognition - Streamlit Demo App

Upload an audio file and predict its emotion using the trained MER model.
"""

import streamlit as st
import numpy as np
import joblib
import os
import tempfile
import pandas as pd
import shap
import matplotlib.pyplot as plt
from src.feature_extraction import extract_features

# Page config
st.set_page_config(
    page_title="Music Emotion Recognition",
    page_icon="🎵",
    layout="centered"
)

# Model path
MODEL_PATH = os.path.join("models", "best_mer_model.pkl")

@st.cache_resource
def load_model():
    """Load the trained model and metadata."""
    if not os.path.exists(MODEL_PATH):
        return None
    
    model_data = joblib.load(MODEL_PATH)
    return model_data

@st.cache_data
def load_background_data(feature_keys):
    """Load a subset of background data for SHAP."""
    FEATURES_FILE = os.path.join("data", "deam_features_v2.csv")
    if not os.path.exists(FEATURES_FILE):
        return None
    
    try:
        df = pd.read_csv(FEATURES_FILE)
        # Select only required features
        X_bg = df[feature_keys].values
        # Use 50 samples for speed
        return X_bg[:50]
    except Exception as e:
        st.error(f"Error loading background data: {e}")
        return None

def get_shap_explainer(_model, background_data):
    """Initialize SHAP explainer."""
    # For Pipeline, we need a wrapper if we want to explain original features
    # But since scaler is part of pipeline, we can explain the whole thing
    return shap.KernelExplainer(_model.predict_proba, background_data)

def simplify_feature_names(names):
    """Translate technical feature names to human-readable ones."""
    friendly_names = []
    
    mapping = {
        'mfcc': 'Sound Texture',
        'centroid': 'Sound Brightness',
        'rolloff': 'High Frequencies',
        'flux': 'Energy Shift',
        'zcr': 'Noisiness (Percussiveness)',
        'rms': 'Loudness (Power)',
        'tempo': 'Tempo (Speed)',
        'chroma': 'Harmonic/Chord Detail',
        'contrast': 'Sound Clarity/Contrast'
    }
    
    suffixes = {
        '_mean': ' (Average)',
        '_std': ' (Variation)',
        '_skew': ' (Consistency)',
        '_kurt': ' (Sharpness/Peaks)'
    }
    
    for name in names:
        friendly = name
        # Replace base part
        for tech, simple in mapping.items():
            if tech in friendly:
                friendly = friendly.replace(tech, simple)
        
        # Replace suffix
        for tech, simple in suffixes.items():
            if tech in friendly:
                friendly = friendly.replace(tech, simple)
        
        # Clean up any remaining underscores and extra spaces
        friendly = friendly.replace('_', ' ').strip()
        friendly_names.append(friendly)
        
    return friendly_names

def predict_emotion(audio_file):
    """Predict emotion from uploaded audio file."""
    
    # Load model
    model_data = load_model()
    
    if model_data is None:
        st.error("❌ Model not found! Please train the model first.")
        st.info("Run: `python train_deam.py`")
        return None
    
    model = model_data['model']
    feature_keys = model_data['feature_keys']
    idx_to_emotion = model_data['idx_to_emotion']
    
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as tmp_file:
        tmp_file.write(audio_file.read())
        tmp_path = tmp_file.name
    
    try:
        # Extract features
        with st.spinner("🎼 Extracting audio features..."):
            feats, feat_names = extract_features(tmp_path, duration=45, sr=22050)
        
        if feats is None:
            st.error("❌ Failed to extract features from audio file.")
            return None
        
        # Ensure feature order matches training
        feature_vector = []
        for key in feature_keys:
            idx = feat_names.index(key)
            feature_vector.append(feats[idx])
        
        X = np.array([feature_vector])
        
        # Predict
        with st.spinner("🤖 Predicting emotion..."):
            prediction = model.predict(X)[0]
            probabilities = model.predict_proba(X)[0]
        
        emotion = idx_to_emotion[prediction]
        confidence = probabilities[prediction] * 100
        
        # Get all probabilities
        emotion_probs = {idx_to_emotion[i]: probabilities[i] * 100 
                        for i in range(len(probabilities))}
        
        return {
            'emotion': emotion,
            'confidence': confidence,
            'all_probabilities': emotion_probs,
            'feature_vector': feature_vector,
            'feature_keys': feature_keys
        }
    
    finally:
        # Clean up temp file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

# Initialize session state for persistence
if 'last_result' not in st.session_state:
    st.session_state['last_result'] = None
if 'show_explanation' not in st.session_state:
    st.session_state['show_explanation'] = False

# UI
st.title("🎵 Music Emotion Recognition")
st.markdown("Upload an audio file to predict its emotional content")

st.markdown("---")

# File uploader
uploaded_file = st.file_uploader(
    "Choose an audio file",
    type=['mp3', 'wav'],
    help="Upload an MP3 or WAV file (recommended: 30-60 seconds)"
)

if uploaded_file is not None:
    # Display audio player
    st.audio(uploaded_file, format='audio/mp3')
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Predict button
        if st.button("🎯 Predict Emotion", type="primary", use_container_width=True):
            st.session_state['last_result'] = predict_emotion(uploaded_file)
            st.session_state['show_explanation'] = False # Reset explanation on new predict
    
    with col2:
        # Reset button
        if st.button("🔄 Reset Results", use_container_width=True):
            st.session_state['last_result'] = None
            st.session_state['show_explanation'] = False
            st.rerun()

    # Display results if they exist in session state
    result = st.session_state['last_result']
    
    if result:
        st.markdown("---")
        
        # Main result
        emotion = result['emotion'].upper()
        confidence = result['confidence']
        
        # Emotion emoji mapping
        emotion_emojis = {
            'happy': '😊',
            'sad': '😢',
            'angry': '😠',
            'relaxing': '😌',
            'neutral': '😐'
        }
        
        emoji = emotion_emojis.get(result['emotion'], '🎵')
        
        # Display result
        st.success(f"### {emoji} Predicted Emotion: **{emotion}**")
        st.metric(label="Confidence", value=f"{confidence:.1f}%")
        
        st.markdown("---")
        
        # Show all probabilities
        st.subheader("📊 Emotion Probabilities")
        
        probs = result['all_probabilities']
        sorted_emotions = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        
        for emotion_name, prob in sorted_emotions:
            emoji = emotion_emojis.get(emotion_name, '🎵')
            st.progress(prob / 100, text=f"{emoji} {emotion_name.capitalize()}: {prob:.1f}%")

        st.markdown("---")
        
        # Explainability Section
        st.subheader("🔍 Explain These Results")
        st.markdown("Want to know which audio features drove this prediction?")
        
        if st.button("📈 Explainability", type="secondary", use_container_width=True) or st.session_state['show_explanation']:
            st.session_state['show_explanation'] = True
            
            with st.spinner("🧠 Calculating SHAP values (this may take a minute)..."):
                model_data = load_model()
                bg_data = load_background_data(result['feature_keys'])
                
                if bg_data is not None:
                    explainer = get_shap_explainer(model_data['model'], bg_data)
                    X_explain = np.array([result['feature_vector']])
                    
                    # Calculate SHAP values for the predicted class
                    prediction_idx = model_data['emotion_mapping'][result['emotion']]
                    shap_values = explainer.shap_values(X_explain, nsamples=100)
                    
                    # Handle multi-class output format of shap_values
                    if isinstance(shap_values, list):
                        sv = shap_values[prediction_idx][0]
                    else:
                        sv = shap_values[0] if len(shap_values.shape) == 2 else shap_values[0, :, prediction_idx]

                    # Create Plot
                    fig, ax = plt.subplots(figsize=(10, 6))
                    feature_names = result['feature_keys']
                    
                    # Sort by impact
                    indices = np.argsort(np.abs(sv))[-10:]
                    
                    # Get friendly names for the top features
                    top_names = [feature_names[i] for i in indices]
                    friendly_top_names = simplify_feature_names(top_names)
                    
                    plt.barh(range(len(indices)), sv[indices], color='#1f77b4')
                    plt.yticks(range(len(indices)), friendly_top_names)
                    plt.title(f"Top 10 Feature Impacts for '{result['emotion'].capitalize()}' Prediction")
                    plt.xlabel("SHAP Value (Impact on Probability)")
                    plt.grid(axis='x', linestyle='--', alpha=0.7)
                    plt.tight_layout()
                    
                    st.pyplot(fig)
                    st.info("""
                        **Quick Guide to Reading This:**
                        - **Blue Bar points Right (Positive):** This feature is a "witness" for the predicted emotion. The longer the bar, the more certain the model is because of this sound.
                        - **Blue Bar points Left (Negative):** This feature actually argued *against* this prediction. The model is being balanced by looking for conflicting evidence.
                        
                        **Top Feature Meanings:**
                        - **Sound Texture (MFCC):** The "feel" or grain of the sound (e.g., smooth piano vs. fuzzy guitar).
                        - **Sound Brightness (Centroid):** How "high-pitched" or "shimmery" the song sounds.
                        - **Sound Clarity (Contrast):** How much the instruments stand out from the background.
                        - **Harmonic Detail (Chroma):** The musical notes and chords used.
                        - **Tempo:** The speed/heartbeat of the song.
                        """)
                else:
                    st.warning("Background data not found. Cannot generate explanation.")

else:
    # Instructions
    st.info("""
    ### 📝 Instructions:
    1. Upload an audio file (MP3 or WAV)
    2. Click "Predict Emotion"
    3. View the predicted emotion and confidence scores
    
    ### 🎭 Supported Emotions:
    - 😊 **Happy**: High energy, positive mood
    - 😌 **Relaxing**: Calm, peaceful, low energy
    - 😠 **Angry**: Intense, negative, high energy
    - 😢 **Sad**: Low energy, negative mood
    - 😐 **Neutral**: Moderate energy and valence
    """)

# Sidebar
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    This app uses a **Machine Learning model** trained on the DEAM dataset to predict emotions in music.
    
    **Model Details:**
    - Features: MFCCs + Spectral Features
    - Algorithm: SVM / KNN
    - Dataset: DEAM (1800+ songs)
    
    **Methodology:**
    Based on the Emotify+ research paper (EURASIP 2025)
    """)
    
    # Check model status
    if os.path.exists(MODEL_PATH):
        st.success("✅ Model loaded")
    else:
        st.error("❌ Model not found")
        st.code("python train_deam.py", language="bash")

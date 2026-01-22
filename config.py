# Music Emotion Recognition - Configuration
# Dataset-agnostic configuration for MER pipeline replication

import os

# ============================================================================
# DATASET CONFIGURATION
# ============================================================================

# Dataset selection (change this to switch datasets)
DATASET_NAME = "emotify_plus"  # Options: "emotify_plus", "mer60", "deap", etc.

# Audio root directory (organized by genre or flat structure)
# For Emotify+: symbolic paths only (no actual audio)
# For public datasets: place audio files here
AUDIO_ROOT_DIR = os.path.join("data", "audio", DATASET_NAME)

# Annotations file with dominant emotion labels
# Expected columns: filename, dominant_emotion
ANNOTATIONS_FILE = os.path.join("data", "annotations", f"{DATASET_NAME}_labels.csv")

# Cached features file
FEATURES_FILE = os.path.join("data", f"{DATASET_NAME}_features.csv")

# ============================================================================
# EMOTION CLASSES (Emotify+ Standard)
# ============================================================================

EMOTION_CLASSES = [
    'happy', 'sad', 'amusing', 'annoying', 'anxious',
    'relaxing', 'dreamy', 'energizing', 'joyful', 'neutral'
]

# ============================================================================
# FEATURE EXTRACTION PARAMETERS
# ============================================================================

# Audio parameters
SAMPLE_RATE = 44100  # Hz
DURATION = 60  # seconds

# Feature set (strictly following the paper)
FEATURE_CONFIG = {
    'n_mfcc': 13,
    'compute_spectral_centroid': True,
    'compute_spectral_rolloff': True,
    'compute_spectral_flux': True,
    'compute_zcr': True,
    'compute_rms': True,
    'compute_tempo': True,
}

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

# K-Nearest Neighbors
KNN_PARAM_GRID = {
    'knn__n_neighbors': [3, 5, 7, 9, 11, 15],
    'knn__weights': ['uniform', 'distance']
}

# Support Vector Machine
SVM_PARAM_GRID = {
    'svm__C': [0.1, 1, 10, 100],
    'svm__gamma': ['scale', 'auto', 0.1, 0.01, 0.001]
}

# ============================================================================
# EVALUATION CONFIGURATION
# ============================================================================

# Cross-validation
CV_FOLDS = 10  # Stratified K-Fold
CV_RANDOM_STATE = 42

# Grid search
GRID_SEARCH_CV_FOLDS = 5
GRID_SEARCH_SCORING = 'f1_macro'
GRID_SEARCH_N_JOBS = -1  # Use all available cores

# ============================================================================
# DATASET STATUS
# ============================================================================

# Set to True when actual audio files are available
AUDIO_FILES_AVAILABLE = False

# Dataset-specific notes
DATASET_NOTES = {
    "emotify_plus": "Reference dataset - annotations only (no audio due to copyright)",
    "mer60": "Public dataset - 60-second clips",
    "deap": "Public dataset - physiological + audio"
}

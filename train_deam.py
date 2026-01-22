"""
DEAM Dataset Training Script

Trains KNN and SVM models on DEAM dataset with categorical emotions.
Saves the best model for inference.
"""

import os
import numpy as np
import csv
import joblib
from tqdm import tqdm
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, roc_auc_score, classification_report, confusion_matrix

from src.feature_extraction import extract_features

# Paths
AUDIO_DIR = os.path.join("data", "audio", "MEMD_audio")
ANNOTATIONS_FILE = os.path.join("data", "annotations", "deam_labels.csv")
FEATURES_FILE = os.path.join("data", "deam_features_v2.csv")
MODEL_DIR = "models"
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_mer_model.pkl")

# Emotion mapping
EMOTION_TO_IDX = {
    'happy': 0,
    'relaxing': 1,
    'angry': 2,
    'sad': 3,
    'neutral': 4
}

IDX_TO_EMOTION = {v: k for k, v in EMOTION_TO_IDX.items()}

def extract_and_save_features(force_extract=False):
    """Extract features from audio files and save to CSV, supports resuming."""
    
    existing_files = set()
    if os.path.exists(FEATURES_FILE) and not force_extract:
        try:
            with open(FEATURES_FILE, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    existing_files.add(row['filename'])
            print(f"Found {len(existing_files)} already processed files in {FEATURES_FILE}")
        except Exception as e:
            print(f"Error reading existing features: {e}")
            existing_files = set()
    elif force_extract and os.path.exists(FEATURES_FILE):
        print(f"Force extract enabled. Overwriting {FEATURES_FILE}")
        # We'll open with 'w' later which will overwrite
    
    # Load annotations
    with open(ANNOTATIONS_FILE, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        annotations = list(reader)
    
    print(f"Found {len(annotations)} annotated songs")
    
    # Extract features
    features_data = []
    
    # Open in append mode if not forcing, else write mode
    mode = 'w' if force_extract or not os.path.exists(FEATURES_FILE) else 'a'
    
    with open(FEATURES_FILE, mode, newline='', encoding='utf-8') as csvfile:
        writer = None
        
        for row in tqdm(annotations, desc="Extracting Features"):
            filename = row['filename']
            emotion = row['dominant_emotion']
            
            if filename in existing_files:
                continue
                
            audio_path = os.path.join(AUDIO_DIR, filename)
            
            if not os.path.exists(audio_path):
                continue
            
            # Extract features
            feats, feat_names = extract_features(audio_path, duration=45, sr=22050)
            
            if feats is None:
                continue
            
            # Create record
            record = {'filename': filename, 'emotion': emotion}
            for i, name in enumerate(feat_names):
                record[name] = feats[i]
            
            if writer is None:
                fieldnames = ['filename', 'emotion'] + feat_names
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                if mode == 'w':
                    writer.writeheader()
            
            writer.writerow(record)
            features_data.append(record)
    
    print(f"Extraction step complete. New features added for {len(features_data)} songs.")
    return load_features_from_csv() # Load all features (old + new)

def load_features_from_csv():
    """Load features from CSV file."""
    features_data = []
    
    with open(FEATURES_FILE, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            processed_row = {'filename': row.get('filename', ''), 'emotion': row['emotion']}
            for k, v in row.items():
                if k not in ['filename', 'emotion']:
                    processed_row[k] = float(v)
            features_data.append(processed_row)
    
    print(f"Loaded {len(features_data)} samples from cache")
    return features_data

def prepare_data(features_data):
    """Convert features to numpy arrays using the LATEST labels from ANNOTATIONS_FILE."""
    
    # Load latest labels from annotations file
    latest_labels = {}
    with open(ANNOTATIONS_FILE, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            latest_labels[row['filename']] = row['dominant_emotion']

    # Get feature keys (exclude non-feature columns)
    keys = list(features_data[0].keys())
    feature_keys = [k for k in keys if k not in ['filename', 'emotion']]
    
    X_list = []
    y_list = []
    
    for d in features_data:
        filename = d['filename']
        # Use latest label if filename exists in cache, else fall back to cached label
        emotion = latest_labels.get(filename, d['emotion'])
        
        f_vec = [d[k] for k in feature_keys]
        X_list.append(f_vec)
        y_list.append(EMOTION_TO_IDX[emotion])
    
    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    
    return X, y, feature_keys

def train_models(X, y):
    """Train and evaluate KNN and SVM models."""
    
    print("\n" + "="*70)
    print("MODEL TRAINING & EVALUATION")
    print("="*70)
    
    # KNN Pipeline
    knn_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsClassifier())
    ])
    
    knn_params = {
        'knn__n_neighbors': [3, 5, 7, 9, 11, 15],
        'knn__weights': ['uniform', 'distance']
    }
    
    # SVM Pipeline
    svm_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(probability=True, kernel='rbf', class_weight='balanced'))
    ])
    
    svm_params = {
        'svm__C': [0.1, 1, 10, 100, 1000],
        'svm__gamma': ['scale', 'auto', 0.1, 0.01, 0.001],
        'svm__kernel': ['rbf', 'poly', 'sigmoid']
    }
    
    # Random Forest Pipeline
    rf_pipe = Pipeline([
        ('rf', RandomForestClassifier(class_weight='balanced', random_state=42))
    ])
    
    rf_params = {
        'rf__n_estimators': [100, 200, 300],
        'rf__max_depth': [None, 10, 20, 30],
        'rf__min_samples_split': [2, 5, 10]
    }
    
    models = [
        ('KNN', knn_pipe, knn_params),
        ('SVM', svm_pipe, svm_params),
        ('RandomForest', rf_pipe, rf_params)
    ]
    
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    
    best_overall_model = None
    best_overall_score = 0
    best_name = ""
    
    print(f"\nEvaluating with 10-Fold Stratified CV...")
    
    for name, pipeline, params in models:
        print(f"\n--- Testing {name} ---")
        y_true_all = []
        y_pred_all = []
        y_proba_all = []
        
        for fold, (train_idx, test_idx) in enumerate(cv.split(X, y)):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Grid search for internal optimization
            clf = GridSearchCV(pipeline, params, cv=5, scoring='f1_macro', n_jobs=-1)
            clf.fit(X_train, y_train)
            
            # Predict
            y_pred = clf.predict(X_test)
            y_proba = clf.predict_proba(X_test)
            
            y_true_all.extend(y_test)
            y_pred_all.extend(y_pred)
            y_proba_all.extend(y_proba)
        
        # Aggregate metrics
        f1 = f1_score(y_true_all, y_pred_all, average='macro')
        auc = roc_auc_score(y_true_all, y_proba_all, multi_class='ovr', average='macro')
        
        print(f"Overall F1 (Macro): {f1:.4f}")
        print(f"Overall ROC-AUC:    {auc:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_true_all, y_pred_all, target_names=[IDX_TO_EMOTION[i] for i in range(5)]))
        
        # Track best model
        if f1 > best_overall_score:
            best_overall_score = f1
            best_name = name
            # Train final model on full dataset with best params from last fold as a heuristic 
            # (or run grid search on full dataset)
            print(f"Optimizing best {name} on full dataset...")
            final_clf = GridSearchCV(pipeline, params, cv=5, scoring='f1_macro', n_jobs=-1)
            final_clf.fit(X, y)
            best_overall_model = final_clf.best_estimator_
            print(f"Best parameters: {final_clf.best_params_}")
    
    print("\n" + "="*70)
    print(f"FINAL CHOICE: {best_name} with F1={best_overall_score:.4f}")
    print("="*70)
    
    return best_overall_model, best_name, {}

def save_model(model, feature_keys):
    """Save trained model and metadata."""
    
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    model_data = {
        'model': model,
        'feature_keys': feature_keys,
        'emotion_mapping': EMOTION_TO_IDX,
        'idx_to_emotion': IDX_TO_EMOTION
    }
    
    joblib.dump(model_data, BEST_MODEL_PATH)
    print(f"\nModel saved to: {BEST_MODEL_PATH}")

def main():
    print("="*70)
    print("DEAM MUSIC EMOTION RECOGNITION - MODEL TRAINING (ENHANCED)")
    print("="*70)
    print()
    
    # Extract features (SET TO FALSE to allow resuming)
    features_data = extract_and_save_features(force_extract=False)
    
    # Prepare data
    X, y, feature_keys = prepare_data(features_data)
    
    print(f"\nDataset Shape: {X.shape}")
    print(f"Number of emotions: {len(np.unique(y))}")
    
    # Train models
    best_model, best_name, results = train_models(X, y)
    
    # Save best model
    save_model(best_model, feature_keys)
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print(f"\nBest model ({best_name}) ready for inference.")
    print(f"Run: streamlit run demo_app.py")

if __name__ == "__main__":
    main()

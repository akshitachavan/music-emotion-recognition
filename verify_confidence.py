import joblib
import numpy as np
import os
import csv
from src.feature_extraction import extract_features

MODEL_PATH = "models/best_mer_model.pkl"
FEATURES_FILE = "data/deam_features_v2.csv"

def verify():
    # Load model
    print(f"Loading model from {MODEL_PATH}...")
    model_data = joblib.load(MODEL_PATH)
    model = model_data['model']
    feature_keys = model_data['feature_keys']
    idx_to_emotion = model_data['idx_to_emotion']
    
    # Load some samples from the features file
    print(f"Loading samples from {FEATURES_FILE}...")
    samples = []
    with open(FEATURES_FILE, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            samples.append(row)
            if len(samples) >= 20: # Just check 20
                break
    
    print(f"Verifying confidence for {len(samples)} samples...")
    confidences = []
    
    # Support for dict input if model expects array
    X_list = []
    y_true = []
    for s in samples:
        vec = [float(s[k]) for k in feature_keys]
        X_list.append(vec)
        y_true.append(s['emotion'])
    
    X = np.array(X_list)
    probs = model.predict_proba(X)
    preds = model.predict(X)
    
    for i in range(len(samples)):
        pred_label = idx_to_emotion[preds[i]]
        conf = probs[i][preds[i]] * 100
        confidences.append(conf)
        print(f"Sample {i+1}: True={y_true[i]:10s} Pred={pred_label:10s} Conf={conf:5.1f}%")
    
    avg_conf = np.mean(confidences)
    print("-" * 30)
    print(f"Average Confidence: {avg_conf:.1f}%")

if __name__ == "__main__":
    verify()

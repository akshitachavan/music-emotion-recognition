import os
import argparse
import numpy as np
import csv
from tqdm import tqdm
from src.dataset_loader import load_dataset, get_class_mapping
from src.feature_extraction import extract_features
from src.train_eval import train_and_evaluate
import config

def main():
    parser = argparse.ArgumentParser(
        description="Music Emotion Recognition - Emotify+ Methodology Replication"
    )
    parser.add_argument('--extract', action='store_true', 
                       help="Force re-extraction of features")
    parser.add_argument('--preprocess', action='store_true', 
                       help="Run preprocessing to compute dominant emotions")
    parser.add_argument('--dataset', type=str, default=config.DATASET_NAME,
                       help=f"Dataset name (default: {config.DATASET_NAME})")
    args = parser.parse_args()
    
    # Update config if dataset specified
    if args.dataset != config.DATASET_NAME:
        config.DATASET_NAME = args.dataset
        config.AUDIO_ROOT_DIR = os.path.join("data", "audio", args.dataset)
        config.ANNOTATIONS_FILE = os.path.join("data", "annotations", f"{args.dataset}_labels.csv")
        config.FEATURES_FILE = os.path.join("data", f"{args.dataset}_features.csv")
    
    print("="*70)
    print("MUSIC EMOTION RECOGNITION - EMOTIFY+ METHODOLOGY REPLICATION")
    print("="*70)
    print(f"Dataset: {config.DATASET_NAME}")
    print(f"Audio Directory: {config.AUDIO_ROOT_DIR}")
    print(f"Annotations: {config.ANNOTATIONS_FILE}")
    print(f"Audio Available: {config.AUDIO_FILES_AVAILABLE}")
    
    if config.DATASET_NAME in config.DATASET_NOTES:
        print(f"Note: {config.DATASET_NOTES[config.DATASET_NAME]}")
    print("="*70)
    print()
    
    # 0. Preprocessing (if requested)
    if args.preprocess:
        print("Running preprocessing to compute dominant emotions...")
        from src.preprocess_annotations import compute_dominant_emotion
        input_csv = "musicemotions_dataset_v2.csv"
        
        if not os.path.exists(input_csv):
            print(f"Error: {input_csv} not found.")
            print("This file is required for Emotify+ preprocessing.")
            return
        
        compute_dominant_emotion(input_csv, config.ANNOTATIONS_FILE)
        print()
    
    # Check if annotations exist
    if not os.path.exists(config.ANNOTATIONS_FILE):
        print(f"Error: Annotations file not found: {config.ANNOTATIONS_FILE}")
        print("\nFor Emotify+ dataset:")
        print("  Run with --preprocess to generate aggregated labels")
        print("\nFor other datasets:")
        print("  Ensure annotations CSV exists with columns: filename, dominant_emotion")
        return
    
    # Check audio availability
    if not config.AUDIO_FILES_AVAILABLE:
        print("*** AUDIO FILES NOT AVAILABLE ***")
        print()
        print("This is a METHODOLOGY REPLICATION without actual audio files.")
        print("The pipeline is ready and waiting for a public audio dataset.")
        print()
        print("To proceed with training:")
        print("  1. Obtain a public MER dataset (e.g., MER60, DEAP)")
        print("  2. Place audio files in: data/audio/<dataset_name>/")
        print("  3. Update config.py: AUDIO_FILES_AVAILABLE = True")
        print("  4. Run: python main.py --dataset <dataset_name> --extract")
        print()
        print("Current pipeline status:")
        print("  [OK] Preprocessing logic (dominant emotion aggregation)")
        print("  [OK] Feature extraction (13 MFCCs + spectral features)")
        print("  [OK] Model training (KNN, SVM with grid search)")
        print("  [OK] Evaluation (stratified 10-fold CV, ROC-AUC, F1-score)")
        print()
        return
    
    # 1. Dataset Loading
    print("Loading dataset...")
    try:
        dataset = load_dataset(config.AUDIO_ROOT_DIR, config.ANNOTATIONS_FILE)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print(f"\nPlease ensure:")
        print(f"  1. Audio files are in '{config.AUDIO_ROOT_DIR}'")
        print(f"  2. Aggregated labels exist at '{config.ANNOTATIONS_FILE}'")
        return

    if not dataset:
        print("No audio files found or matched with annotations.")
        print(f"Check that audio files exist in '{config.AUDIO_ROOT_DIR}'")
        return
        
    print(f"Found {len(dataset)} samples with dominant emotion labels.")
    
    # 2. Feature Extraction
    features_exist = os.path.exists(config.FEATURES_FILE)
    
    dataset_features = []
    
    if not features_exist or args.extract:
        print("Extracting features (this may take a while)...")
        
        feature_fieldnames = None
        
        with open(config.FEATURES_FILE, 'w', newline='', encoding='utf-8') as csvfile:
            writer = None
            
            for row in tqdm(dataset, desc="Processing Audio"):
                path = row['file_path']
                emotion = row['emotion']
                
                feats, feat_names = extract_features(
                    path, 
                    duration=config.DURATION, 
                    sr=config.SAMPLE_RATE
                )
                
                if feats is not None:
                    record = {'emotion': emotion}
                    for i, name in enumerate(feat_names):
                        record[name] = feats[i]
                    
                    if writer is None:
                        feature_fieldnames = ['emotion'] + feat_names
                        writer = csv.DictWriter(csvfile, fieldnames=feature_fieldnames)
                        writer.writeheader()
                    
                    writer.writerow(record)
                    dataset_features.append(record)
                else:
                    print(f"Skipping {path}")
                    
        print(f"Features saved to {config.FEATURES_FILE}")
        
    else:
        print(f"Loading cached features from {config.FEATURES_FILE}...")
        with open(config.FEATURES_FILE, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                processed_row = {'emotion': row['emotion']}
                for k, v in row.items():
                    if k != 'emotion':
                        processed_row[k] = float(v)
                dataset_features.append(processed_row)
        
    # 3. Preparation
    print("Preparing data for training...")
    
    class_mapping = get_class_mapping()
    valid_classes = set(class_mapping.keys())
    
    valid_data = [d for d in dataset_features if d['emotion'] in valid_classes]
    
    if not valid_data:
         print("No valid data points found.")
         return

    keys = list(valid_data[0].keys())
    feature_keys = [k for k in keys if k != 'emotion']
    
    X_list = []
    y_list = []
    
    for d in valid_data:
        f_vec = [d[k] for k in feature_keys]
        X_list.append(f_vec)
        y_list.append(class_mapping[d['emotion']])
        
    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    
    print(f"Feature Matrix Shape: {X.shape}")
    print(f"Labels Shape: {y.shape}")
    
    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        print("Error: Need at least 2 emotion classes for classification.")
        print(f"Found classes: {unique_classes}")
        return

    # 4. Training & Evaluation
    print("\n" + "="*70)
    print("TRAINING & EVALUATION")
    print("="*70)
    train_and_evaluate(X, y)
    print("\n" + "="*70)
    print("REPLICATION PIPELINE COMPLETED")
    print("="*70)

if __name__ == "__main__":
    main()

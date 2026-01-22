# Music Emotion Recognition - DEAM Dataset

Complete pipeline for training and deploying a Music Emotion Recognition system using the DEAM dataset.

## 🎯 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Preprocess DEAM Annotations
```bash
python src/preprocess_deam.py
```

This maps valence-arousal annotations to 5 categorical emotions:
- **Happy**: High valence, high arousal
- **Relaxing**: High valence, low arousal
- **Angry**: Low valence, high arousal
- **Sad**: Low valence, low arousal
- **Neutral**: Mid valence, mid arousal

### 3. Train Models
```bash
python train_deam.py
```

This will:
- Extract audio features (MFCCs + spectral features)
- Train KNN and SVM models with grid search
- Evaluate using stratified 10-fold cross-validation
- Save the best model to `models/best_mer_model.pkl`

**Note**: Feature extraction takes ~1-2 hours for 1800 songs. Features are cached for future runs.

### 4. Run Demo App
```bash
streamlit run demo_app.py
```

Upload an audio file and get emotion predictions!

---

## 📁 Project Structure

```
.
├── data/
│   ├── audio/
│   │   └── MEMD_audio/          # 1800+ MP3 files
│   ├── annotations/
│   │   ├── deam_labels.csv      # Categorical emotion labels
│   │   └── annotations averaged per song/
│   │       └── song_level/      # Original DEAM V-A annotations
│   └── deam_features.csv        # Cached features
│
├── models/
│   └── best_mer_model.pkl       # Trained model
│
├── src/
│   ├── preprocess_deam.py       # V-A → categorical mapping
│   ├── feature_extraction.py   # Librosa feature extraction
│   └── ...
│
├── train_deam.py                # Training script
├── demo_app.py                  # Streamlit frontend
└── requirements.txt
```

---

## 🎵 Features Extracted

Following the Emotify+ methodology:

| Feature | Components | Aggregation |
|---------|-----------|-------------|
| MFCCs | 13 coefficients | mean + std |
| Spectral Centroid | 1 | mean + std |
| Spectral Rolloff | 1 | mean + std |
| Spectral Flux | 1 | mean + std |
| Zero Crossing Rate | 1 | mean + std |
| RMS Energy | 1 | mean + std |
| Tempo | 1 | mean + std |

**Total**: 30 features per audio clip

---

## 🤖 Models

### K-Nearest Neighbors
- Grid search: `n_neighbors` ∈ {3, 5, 7, 9, 11}
- Weights: {uniform, distance}
- Feature scaling: StandardScaler

### Support Vector Machine
- Kernel: RBF
- Grid search: `C` ∈ {0.1, 1, 10, 100}, `gamma` ∈ {scale, auto, 0.01, 0.001}
- Feature scaling: StandardScaler
- Class balancing enabled

---

## 📊 Evaluation

- **Cross-Validation**: Stratified 10-fold
- **Metrics**: F1-score (macro), ROC-AUC (macro)
- **Best Model Selection**: Highest F1-score

---

## 🎭 Emotion Mapping

Based on Russell's Circumplex Model of Affect:

```
        High Arousal
             |
    Angry ---|--- Happy
             |
Low Valence -+- High Valence
             |
      Sad ---|--- Relaxing
             |
        Low Arousal
```

**Neutral**: Mid-range valence and arousal

---

## 🚀 Usage Examples

### Training
```bash
# First time (extracts features)
python train_deam.py

# Subsequent runs (uses cached features)
python train_deam.py
```

### Inference (Streamlit App)
```bash
streamlit run demo_app.py
```

Then:
1. Upload an MP3/WAV file
2. Click "Predict Emotion"
3. View results with confidence scores

### Programmatic Inference
```python
import joblib
import numpy as np
from src.feature_extraction import extract_features

# Load model
model_data = joblib.load('models/best_mer_model.pkl')
model = model_data['model']
idx_to_emotion = model_data['idx_to_emotion']

# Extract features
feats, _ = extract_features('path/to/audio.mp3', duration=45, sr=22050)
X = np.array([feats])

# Predict
prediction = model.predict(X)[0]
emotion = idx_to_emotion[prediction]
print(f"Predicted emotion: {emotion}")
```

---

## 📈 Expected Performance

Based on DEAM dataset characteristics:
- **Dataset Size**: ~1800 songs
- **Emotion Distribution**: Balanced across 5 classes
- **Expected F1-score**: 0.50-0.65 (macro)
- **Expected ROC-AUC**: 0.65-0.75 (macro)

---

## 🔧 Troubleshooting

### Feature Extraction is Slow
- **Normal**: Processing 1800 songs takes 1-2 hours
- **Solution**: Features are cached in `data/deam_features.csv`
- **Tip**: Use `force_extract=False` (default) to skip re-extraction

### Model Not Found Error
```bash
# Train the model first
python train_deam.py
```

### Audio File Not Supported
- Supported formats: MP3, WAV
- Recommended: 30-60 second clips
- Sample rate: Any (resampled to 22050 Hz)

---

## 📚 References

- **Paper**: "Emotional response to music: the Emotify+ dataset" (EURASIP 2025)
- **Dataset**: DEAM (Database for Emotional Analysis of Music)
- **Methodology**: Classical ML for Music Emotion Recognition

---

## ✨ Features

✅ Complete preprocessing pipeline  
✅ Robust feature extraction  
✅ Model training with cross-validation  
✅ Model persistence (save/load)  
✅ Interactive web interface  
✅ Confidence scores and probabilities  
✅ Clean, modern UI  

---

**Status**: Ready for training and deployment!

# Music Emotion Recognition - Emotify+ Methodology Replication

This project replicates the methodology from:
**"Emotional response to music: the Emotify+ dataset"** (EURASIP Journal, 2025)

## Project Status

✅ **METHODOLOGY IMPLEMENTATION COMPLETE**

This is an **academic methodology replication** following standard practice in Music Emotion Recognition (MER) research when copyrighted audio is unavailable.

### What's Implemented

- ✅ **Preprocessing**: Dominant emotion aggregation from multi-user annotations
- ✅ **Feature Extraction**: 13 MFCCs + spectral features (centroid, rolloff, flux, ZCR, RMS, tempo)
- ✅ **Models**: K-Nearest Neighbors (KNN) and Support Vector Machine (SVM) with grid search
- ✅ **Evaluation**: Stratified 10-fold cross-validation, ROC-AUC, F1-score (macro)
- ✅ **Dataset-Agnostic**: Configurable for any audio dataset

### Current Status

⚠️ **Waiting for Public Audio Dataset**

The Emotify+ dataset provides only annotations (no audio due to copyright).
The pipeline is ready to run on any compatible public MER dataset.

## Project Structure

```
.
├── config.py                    # Centralized configuration
├── main.py                      # Main pipeline entry point
├── requirements.txt             # Python dependencies
├── musicemotions_dataset_v2.csv # Emotify+ annotations (reference)
├── data/
│   ├── annotations/
│   │   └── emotify_plus_labels.csv  # Aggregated dominant emotions (399 songs)
│   └── audio/
│       └── <dataset_name>/      # Place audio files here
└── src/
    ├── preprocess_annotations.py  # Compute dominant emotions
    ├── dataset_loader.py          # Load audio + labels
    ├── feature_extraction.py      # Librosa feature extraction
    └── train_eval.py              # KNN/SVM training & evaluation
```

## Usage

### 1. Preprocess Annotations (Emotify+ Reference)

```bash
python main.py --preprocess
```

Generates `data/annotations/emotify_plus_labels.csv` with dominant emotions.

### 2. Add Public Audio Dataset

Place audio files in:
```
data/audio/<dataset_name>/
```

Update `config.py`:
```python
DATASET_NAME = "your_dataset_name"
AUDIO_FILES_AVAILABLE = True
```

### 3. Run Full Pipeline

```bash
# Extract features and train models
python main.py --dataset your_dataset_name --extract

# Use cached features
python main.py --dataset your_dataset_name
```

## Emotion Classes (Emotify+ Standard)

1. happy
2. sad
3. amusing
4. annoying
5. anxious
6. relaxing
7. dreamy
8. energizing
9. joyful
10. neutral

## Feature Set (Strictly Following Paper)

- **MFCCs**: 13 coefficients (mean + std)
- **Spectral Centroid**: mean + std
- **Spectral Rolloff**: mean + std
- **Spectral Flux**: mean + std
- **Zero Crossing Rate**: mean + std
- **RMS Energy**: mean + std
- **Tempo**: BPM (mean + std)

**Total**: 30 features per audio clip

## Models

### K-Nearest Neighbors (Primary Baseline)
- Grid search: `n_neighbors` ∈ {3, 5, 7, 9, 11, 15}
- Weights: {uniform, distance}

### Support Vector Machine
- Kernel: RBF
- Grid search: `C` ∈ {0.1, 1, 10, 100}, `gamma` ∈ {scale, auto, 0.1, 0.01, 0.001}
- Feature scaling: StandardScaler

## Evaluation Protocol

- **Cross-Validation**: Stratified 10-fold
- **Metrics**: ROC-AUC (macro), F1-score (macro)
- **Random State**: 42 (reproducibility)

## Dependencies

```
numpy
scikit-learn
librosa
soundfile
tqdm
```

Install:
```bash
pip install -r requirements.txt
```

## Compatible Public Datasets

Suggested datasets for testing this pipeline:

1. **DEAM** (MediaEval Database for Emotional Analysis in Music)
2. **MER60** (60-second music clips with emotion labels)
3. **AMG1608** (All Music Guide dataset)
4. **MTG-Jamendo** (Creative Commons licensed)

## Notes

- This implementation strictly follows the paper's methodology
- No deep learning (classical ML only)
- Focus on reproducibility and clarity
- Ready for extension to other MER datasets

## Citation

If using this methodology, cite the original paper:
```
"Emotional response to music: the Emotify+ dataset"
EURASIP Journal on Audio, Speech, and Music Processing, 2025
```

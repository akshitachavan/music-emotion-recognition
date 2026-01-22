import librosa
import numpy as np
import warnings
from scipy.stats import skew, kurtosis

# Suppress librosa warnings for short clips if necessary
warnings.filterwarnings('ignore', category=UserWarning)

def compute_spectral_flux(S):
    """
    Computes spectral flux as the L2 norm of the difference between consecutive spectral frames.
    """
    # S is magnitude spectrogram
    flux = np.sqrt(np.sum(np.diff(S, axis=1)**2, axis=0))
    # Pad to match original length (diff reduces length by 1)
    return np.pad(flux, (1, 0))

def extract_features(file_path, duration=60, sr=22050):
    """
    Extracts an enhanced set of features for Music Emotion Recognition.
    
    Features:
    - 13 MFCCs
    - Spectral Centroid
    - Spectral Rolloff
    - Spectral Flux
    - Zero Crossing Rate
    - RMS Energy
    - Chroma STFT (New)
    - Spectral Contrast (New)
    - Tempo
    
    Aggregation: Mean, Std Dev, Skewness, and Kurtosis for each.
    """
    try:
        y, sr = librosa.load(file_path, sr=sr, duration=duration)
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None, []

    if len(y) == 0:
        return None, []

    # STFT for spectral features
    S_complex = librosa.stft(y)
    S = np.abs(S_complex)
    
    # 1. MFCCs (13)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    
    # 2. Spectral Centroid
    cent = librosa.feature.spectral_centroid(S=S)
    
    # 3. Spectral Rolloff
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr)
    
    # 4. Spectral Flux
    flux = compute_spectral_flux(S)
    
    # 5. Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(y)
    
    # 6. RMS Energy
    rms = librosa.feature.rms(y=y)
    
    # 7. Chroma STFT (Harmonic content)
    chroma = librosa.feature.chroma_stft(S=S, sr=sr)
    
    # 8. Spectral Contrast (Texture/Dynamic range)
    contrast = librosa.feature.spectral_contrast(S=S, sr=sr)
    
    # 9. Tempo
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    if isinstance(tempo, np.ndarray):
        tempo = tempo[0] if len(tempo) > 0 else 0
        
    vector_features = {
        'mfcc': mfcc,
        'centroid': cent,
        'rolloff': rolloff,
        'flux': flux.reshape(1, -1),
        'zcr': zcr,
        'rms': rms,
        'chroma': chroma,
        'contrast': contrast
    }
    
    feature_vector = []
    feature_names = []
    
    # Aggregation loop
    for name, data in vector_features.items():
        # Aggregating across time axis=1
        m = np.mean(data, axis=1)
        s = np.std(data, axis=1)
        sk = skew(data, axis=1)
        ku = kurtosis(data, axis=1)
        
        num_components = data.shape[0]
        
        for i in range(num_components):
            prefix = f"{name}_{i+1}" if num_components > 1 else name
            
            feature_vector.extend([m[i], s[i], sk[i], ku[i]])
            feature_names.extend([
                f'{prefix}_mean', 
                f'{prefix}_std', 
                f'{prefix}_skew', 
                f'{prefix}_kurt'
            ])
            
    # Add Tempo (single value)
    feature_vector.append(float(tempo))
    feature_names.append('tempo')
    
    return np.array(feature_vector), feature_names

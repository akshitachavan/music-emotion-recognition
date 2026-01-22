"""
DEAM Dataset Preprocessing: Valence-Arousal to Categorical Emotions

Maps continuous valence-arousal annotations to 5 categorical emotions:
- happy: high valence, high arousal
- relaxing: high valence, low arousal  
- angry: low valence, high arousal
- sad: low valence, low arousal
- neutral: mid valence, mid arousal

Based on Russell's circumplex model of affect.
"""

import os
import csv
import glob

def map_va_to_emotion(valence, arousal, v_threshold=5.0, a_threshold=5.0):
    """
    Maps valence-arousal values to categorical emotion.
    
    Args:
        valence (float): Valence score (1-9 scale)
        arousal (float): Arousal score (1-9 scale)
        v_threshold (float): Threshold for high/low valence
        a_threshold (float): Threshold for high/low arousal
        
    Returns:
        str: Emotion label
    """
    # Define neutral zone (narrowed for better specificity)
    neutral_margin = 0.75
    
    # Check if in neutral zone (mid valence AND mid arousal)
    if (abs(valence - 5.0) < neutral_margin and 
        abs(arousal - 5.0) < neutral_margin):
        return 'neutral'
    
    # Quadrant-based mapping
    if valence >= v_threshold:
        if arousal >= a_threshold:
            return 'happy'  # Q1: high valence, high arousal
        else:
            return 'relaxing'  # Q4: high valence, low arousal
    else:
        if arousal >= a_threshold:
            return 'angry'  # Q2: low valence, high arousal
        else:
            return 'sad'  # Q3: low valence, low arousal

def process_deam_annotations(annotations_dir, audio_dir, output_file):
    """
    Processes DEAM annotations and creates categorical emotion labels.
    
    Args:
        annotations_dir (str): Path to DEAM annotations directory
        audio_dir (str): Path to audio files directory
        output_file (str): Output CSV file path
    """
    
    # Find all annotation files
    annotation_files = glob.glob(os.path.join(annotations_dir, "*.csv"))
    
    if not annotation_files:
        print(f"No annotation files found in {annotations_dir}")
        return
    
    print(f"Found {len(annotation_files)} annotation file(s)")
    
    # Collect all annotations
    all_annotations = {}
    
    for ann_file in annotation_files:
        print(f"Reading: {os.path.basename(ann_file)}")
        
        with open(ann_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            for row in reader:
                # Clean whitespace
                row = {k.strip(): v.strip() for k, v in row.items()}
                
                song_id = row.get('song_id', '').strip()
                if not song_id:
                    continue
                
                try:
                    valence = float(row.get('valence_mean', row.get(' valence_mean', 0)))
                    arousal = float(row.get('arousal_mean', row.get(' arousal_mean', 0)))
                except (ValueError, KeyError):
                    continue
                
                # Map to emotion
                emotion = map_va_to_emotion(valence, arousal)
                
                # Store
                all_annotations[song_id] = {
                    'song_id': song_id,
                    'valence': valence,
                    'arousal': arousal,
                    'emotion': emotion
                }
    
    print(f"\nProcessed {len(all_annotations)} unique songs")
    
    # Match with audio files
    audio_files = glob.glob(os.path.join(audio_dir, "*.mp3"))
    print(f"Found {len(audio_files)} audio files")
    
    matched_data = []
    
    for audio_path in audio_files:
        filename = os.path.basename(audio_path)
        song_id = os.path.splitext(filename)[0]  # Remove .mp3
        
        if song_id in all_annotations:
            matched_data.append({
                'filename': filename,
                'song_id': song_id,
                'valence': all_annotations[song_id]['valence'],
                'arousal': all_annotations[song_id]['arousal'],
                'dominant_emotion': all_annotations[song_id]['emotion']
            })
    
    print(f"Matched {len(matched_data)} songs with audio files")
    
    # Count emotion distribution
    emotion_counts = {}
    for item in matched_data:
        emotion = item['dominant_emotion']
        emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
    
    print("\nEmotion Distribution:")
    for emotion in sorted(emotion_counts.keys()):
        print(f"  {emotion:12s}: {emotion_counts[emotion]:4d}")
    
    # Save to CSV
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['filename', 'song_id', 'valence', 'arousal', 'dominant_emotion']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(matched_data)
    
    print(f"\nSaved to: {output_file}")
    print(f"Total samples: {len(matched_data)}")

if __name__ == "__main__":
    # Paths
    ANNOTATIONS_DIR = os.path.join("data", "annotations", "annotations averaged per song", "song_level")
    AUDIO_DIR = os.path.join("data", "audio", "MEMD_audio")
    OUTPUT_FILE = os.path.join("data", "annotations", "deam_labels.csv")
    
    print("="*70)
    print("DEAM Dataset Preprocessing: Valence-Arousal → Categorical Emotions")
    print("="*70)
    print()
    
    process_deam_annotations(ANNOTATIONS_DIR, AUDIO_DIR, OUTPUT_FILE)
    
    print()
    print("="*70)
    print("Preprocessing Complete!")
    print("="*70)

import os
import csv

def load_dataset(audio_root_dir, annotations_file):
    """
    Loads the Emotify+ dataset audio paths and dominant emotion labels.
    
    Args:
        audio_root_dir (str): Root directory containing audio files (organized by genre).
        annotations_file (str): Path to aggregated CSV with dominant emotions.
        
    Returns:
        list: List of dicts with 'file_path', 'emotion'.
    """
    if not os.path.exists(annotations_file):
        raise FileNotFoundError(f"Annotations file not found: {annotations_file}")
    
    data = []
    
    valid_emotions = {
        'happy', 'sad', 'amusing', 'annoying', 'anxious',
        'relaxing', 'dreamy', 'energizing', 'joyful', 'neutral'
    }
    
    with open(annotations_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        
        if not reader.fieldnames:
            return []
        
        for row in reader:
            # Clean whitespace
            row = {k.strip(): v.strip() for k, v in row.items()}
            
            # Expected columns from preprocessing: 'filename', 'dominant_emotion'
            if 'filename' not in row or 'dominant_emotion' not in row:
                continue
            
            # filename is like "pop/1.mp3" or "electronic/100.mp3"
            filename = row['filename']
            emotion = row['dominant_emotion'].lower()
            
            if emotion not in valid_emotions:
                continue
            
            # Construct full path
            fpath = os.path.join(audio_root_dir, filename)
            
            if os.path.exists(fpath):
                data.append({'file_path': fpath, 'emotion': emotion})
            else:
                # Try without genre prefix if file is directly in audio_root_dir
                basename = os.path.basename(filename)
                fpath_alt = os.path.join(audio_root_dir, basename)
                if os.path.exists(fpath_alt):
                    data.append({'file_path': fpath_alt, 'emotion': emotion})
    
    return data

def get_class_mapping():
    return {
        'happy': 0, 'sad': 1, 'amusing': 2, 'annoying': 3, 'anxious': 4,
        'relaxing': 5, 'dreamy': 6, 'energizing': 7, 'joyful': 8, 'neutral': 9
    }

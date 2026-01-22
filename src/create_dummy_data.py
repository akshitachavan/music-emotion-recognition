import os
import csv
import numpy as np
import soundfile as sf
import random

def generate_dummy_data(data_dir, annotations_file, num_samples_per_class=12):
    """Generates balanced synthetic audio files for testing."""
    os.makedirs(data_dir, exist_ok=True)
    
    emotions = [
        'happy', 'sad', 'amusing', 'annoying', 'anxious', 
        'relaxing', 'dreamy', 'energizing', 'joyful', 'neutral'
    ]
    
    data = []
    # Use very low SR and duration to make 120 files fast
    sr = 8000 
    duration = 1 
    
    print(f"Generating balanced dummy dataset ({num_samples_per_class} per class)...")
    
    for emotion in emotions:
        for i in range(num_samples_per_class):
            unique_id = f"{emotion}_{i:03d}"
            filename = f"track_{unique_id}.mp3"
            filepath = os.path.join(data_dir, filename)
            
            # Simple tone
            t = np.linspace(0, duration, int(sr * duration))
            # Different freq per emotion to maybe help ML predict something non-random?
            # Not necessary strictly, but good for sanity.
            base_freq = (emotions.index(emotion) + 1) * 100 
            freq = base_freq + random.uniform(-20, 20)
            
            y = 0.5 * np.sin(2 * np.pi * freq * t)
            
            try:
                sf.write(filepath, y, sr) 
            except Exception as e:
                print(f"Error writing audio: {e}")
                continue
                
            data.append({'filename': filename, 'emotion': emotion})
        
    with open(annotations_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['filename', 'emotion'])
        writer.writeheader()
        writer.writerows(data)
        
    print(f"Dummy dataset created with {len(data)} samples.")

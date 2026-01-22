import csv
from collections import Counter
import os

def compute_dominant_emotion(input_csv, output_csv):
    """
    Aggregates multiple user annotations per song and computes dominant emotion.
    
    Args:
        input_csv (str): Path to musicemotions_dataset_v2.csv
        output_csv (str): Path to output aggregated labels CSV
    """
    
    # Valid emotions from the paper
    valid_emotions = {
        'happy', 'sad', 'amusing', 'annoying', 'anxious',
        'relaxing', 'dreamy', 'energizing', 'joyful', 'neutral'
    }
    
    # Dictionary to store all feelings per file
    file_emotions = {}
    
    print(f"Reading annotations from {input_csv}...")
    
    with open(input_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        
        for row in reader:
            filename = row.get('fileName', '').strip()
            feeling = row.get('Feeling', '').strip().lower()
            
            if not filename or not feeling:
                continue
                
            # Filter to valid emotions only
            if feeling not in valid_emotions:
                continue
            
            if filename not in file_emotions:
                file_emotions[filename] = []
            
            file_emotions[filename].append(feeling)
    
    print(f"Found {len(file_emotions)} unique audio files.")
    
    # Compute dominant emotion for each file
    aggregated_data = []
    
    for filename, emotions in file_emotions.items():
        # Count occurrences
        emotion_counts = Counter(emotions)
        
        # Get most common (dominant) emotion
        dominant_emotion, count = emotion_counts.most_common(1)[0]
        
        aggregated_data.append({
            'filename': filename,
            'dominant_emotion': dominant_emotion
        })
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    
    # Write aggregated CSV
    print(f"Writing aggregated labels to {output_csv}...")
    
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['filename', 'dominant_emotion'])
        writer.writeheader()
        writer.writerows(aggregated_data)
    
    print(f"Preprocessing complete. {len(aggregated_data)} songs with dominant emotions.")
    
    # Print distribution
    emotion_dist = Counter([d['dominant_emotion'] for d in aggregated_data])
    print("\nDominant Emotion Distribution:")
    for emotion, count in sorted(emotion_dist.items()):
        print(f"  {emotion:12s}: {count:3d}")

if __name__ == "__main__":
    input_file = "musicemotions_dataset_v2.csv"
    output_file = os.path.join("data", "annotations", "emotify_plus_labels.csv")
    
    compute_dominant_emotion(input_file, output_file)

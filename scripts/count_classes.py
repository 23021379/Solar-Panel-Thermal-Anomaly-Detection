import json
import os
from collections import Counter

def count_anomaly_classes(json_path):
    if not os.path.exists(json_path):
        print(f"Error: File not found at {json_path}")
        return

    with open(json_path, 'r') as f:
        data = json.load(f)

    # Extract all anomaly_class values
    classes = [entry['anomaly_class'] for entry in data.values()]
    
    # Count occurrences
    counts = Counter(classes)
    
    print("-" * 30)
    print(f"{'Anomaly Class':<20} | {'Count':<6}")
    print("-" * 30)
    
    # Sort by count (descending)
    for anomaly_type, count in counts.most_common():
        print(f"{anomaly_type:<20} | {count:<6}")
    
    print("-" * 30)
    print(f"Total Modules: {len(classes)}")

if __name__ == "__main__":
    metadata_path = r"E:\UNI\computer vision\2020-02-14_InfraredSolarModules\InfraredSolarModules\module_metadata.json"
    count_anomaly_classes(metadata_path)

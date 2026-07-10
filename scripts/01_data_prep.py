import json
import pandas as pd
from sklearn.model_selection import train_test_split
import os

def prep_data(json_path='E:\\UNI\\computer vision\\2020-02-14_InfraredSolarModules\\InfraredSolarModules\\module_metadata.json', output_dir='E:\\UNI\\computer vision\\2020-02-14_InfraredSolarModules\\InfraredSolarModules\\data_splits'):
    # Load JSON
    print("Loading", json_path)
    with open(json_path, 'r') as f:
        metadata = json.load(f)

    # Parse into a list of dicts
    records = []
    for image_id, info in metadata.items():
        records.append({
            'image_id': image_id,
            'image_filepath': info.get('image_filepath'),
            'anomaly_class': info.get('anomaly_class')
        })
    
    df = pd.DataFrame(records)
    
    # Create Binary Label: 0 for Healthy, 1 for Anomaly
    df['label'] = df['anomaly_class'].apply(lambda x: 0 if x == 'No-Anomaly' else 1)

    print("Original Class Distribution:")
    print(df['anomaly_class'].value_counts())
    
    print("\nImbalanced Binary Label Distribution (for Ablation):")
    label_counts = df['label'].value_counts()
    print(label_counts)
    print("Ratio:", label_counts.values / label_counts.sum())
    
    # Split the imbalanced set into Train (70%) and Temp (30%)
    train_df, temp_df = train_test_split(
        df, test_size=0.30, 
        stratify=df['label'], 
        random_state=42
    )
    
    # Split Temp into Val (15%) and Test (15%)
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, 
        stratify=temp_df['label'], 
        random_state=42
    )
    
    # Create output dir
    os.makedirs(output_dir, exist_ok=True)
    
    train_df.to_csv(os.path.join(output_dir, 'train.csv'), index=False)
    val_df.to_csv(os.path.join(output_dir, 'val.csv'), index=False)
    test_df.to_csv(os.path.join(output_dir, 'test.csv'), index=False)
    
    print(f"\nGenerated Splits:")
    print(f"Train: {len(train_df)} samples")
    print(f"Val:   {len(val_df)} samples")
    print(f"Test:  {len(test_df)} samples")

if __name__ == '__main__':
    prep_data()

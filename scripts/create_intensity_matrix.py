import os
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt

def create_intensity_matrix():
    metadata_path = r"E:\UNI\computer vision\2020-02-14_InfraredSolarModules\InfraredSolarModules\module_metadata.json"
    images_dir = r"E:\UNI\computer vision\2020-02-14_InfraredSolarModules\InfraredSolarModules\images"
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
        
    anomalous_images = []
    normal_images = []
    
    for key, info in metadata.items():
        if info['anomaly_class'] == 'No-Anomaly':
            normal_images.append(info['image_filepath'])
        else:
            anomalous_images.append(info['image_filepath'])
            
    # we need 480 of each
    np.random.seed(42) # for reproducibility
    np.random.shuffle(anomalous_images)
    np.random.shuffle(normal_images)
    
    anomalous_images = anomalous_images[:480]
    normal_images = normal_images[:480]
    
    # ensure we have enough
    if len(anomalous_images) < 480 or len(normal_images) < 480:
        print(f"Warning: Not enough images found! Found {len(anomalous_images)} anomalous and {len(normal_images)} normal.")
        
    matrix_rows = []
    
    for img_path_rel in (anomalous_images + normal_images):
        img_path = os.path.join(os.path.dirname(images_dir), img_path_rel)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            # We want to flatten to 1x960
            flattened = img.flatten()
            matrix_rows.append(flattened)
            
    intensity_matrix = np.array(matrix_rows)
    print(f"Created matrix with shape: {intensity_matrix.shape}")
    
    plt.figure(figsize=(10, 10))
    plt.imshow(intensity_matrix, cmap='gray', aspect='auto')
    plt.title("Intensity Matrix (Top 480: Anomalous, Bottom 480: Normal)")
    plt.ylabel("Image Index")
    plt.xlabel("Pixel Feature Index (Flattened)")
    plt.colorbar(label="Intensity")
    plt.axhline(y=len(anomalous_images), color='r', linestyle='--', label='Class Separation')
    plt.legend()
    plt.savefig(r'E:\UNI\computer vision\2020-02-14_InfraredSolarModules\InfraredSolarModules\intensity_matrix.png')
    plt.show()

if __name__ == "__main__":
    create_intensity_matrix()

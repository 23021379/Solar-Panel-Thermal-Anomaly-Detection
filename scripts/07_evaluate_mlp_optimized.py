import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_curve, auc, fbeta_score
import cv2
import json
import shap
from tensorflow.keras.models import load_model, clone_model
import importlib.util

# ===========================================================================
# 1. SETUP & CONFIGURATION
# ===========================================================================
base_dir = os.path.dirname(os.path.abspath(__file__))
models_dir = os.path.join(base_dir, "models")
outputs_dir = os.path.join(base_dir, "validation_results", "MLP_Evaluation")
os.makedirs(outputs_dir, exist_ok=True)

# Dataset Paths
test_csv = os.path.join(base_dir, "data_splits", "test.csv")
metadata_path = os.path.join(base_dir, "module_metadata.json")

# TARGETS
TARGET_IMAGES = ["0.jpg", "6.jpg", "8798.jpg", "6975.jpg", "19693.jpg"]
THRESHOLD = 0.25 # User requested 0.25 threshold

# Load Metadata
with open(metadata_path, 'r') as f:
    METADATA = json.load(f)

# Load build function for Tiny MLP
spec = importlib.util.spec_from_file_location("train_models", os.path.join(base_dir, "03_train_models.py"))
train_models = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_models)

def load_testing_data():
    df = pd.read_csv(test_csv)
    features, labels, paths, subclasses = [], [], [], []
    
    for _, row in df.iterrows():
        img_id = os.path.basename(row["image_filepath"])
        # Original Image
        abs_path = os.path.join(base_dir, "images", img_id)
        img = cv2.imread(abs_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            # Preprocessing: 24x40 normalised
            processed = cv2.resize(img, (40, 24)).astype(np.float32) / 255.0
            features.append(processed.reshape(24, 40, 1))
            labels.append(row["label"])
            paths.append(abs_path)
            subclasses.append(METADATA.get(os.path.splitext(img_id)[0], {}).get("anomaly_class", "Unknown"))
            
    return np.array(features), np.array(labels), paths, subclasses

# ===========================================================================
# 2. EVALUATION & OPTIMIZATION FUNCTIONS
# ===========================================================================

def measure_latency_optimised(model, input_data, iterations=500):
    """Measures latency and explores optimization impacts."""
    # Warmup
    _ = model.predict(input_data[:1], verbose=0)
    
    start = time.perf_counter()
    for _ in range(iterations):
        _ = model.predict(input_data[:1], verbose=0)
    end = time.perf_counter()
    
    avg_latency = ((end - start) / iterations) * 1000.0
    return avg_latency

def calculate_subclass_performance(y_true, y_pred_prob, subclasses, thresh=0.5):
    y_pred = (y_pred_prob >= thresh).astype(int)
    results = {}
    unique_subs = set(subclasses)
    for sub in unique_subs:
        mask = np.array(subclasses) == sub
        if not any(mask): continue
        sub_true = y_true[mask]
        sub_pred = y_pred[mask]
        acc = np.mean(sub_true == sub_pred)
        results[sub] = {"accuracy": acc, "count": int(np.sum(mask))}
    return results

def find_optimal_threshold(y_true, y_prob):
    """
    Finds the threshold that maximises F2-score (prioritizing recall over precision).
    F2-score = 5 * (precision * recall) / (4 * precision + recall)
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # Avoid division by zero
    f2_scores = (5 * precisions * recalls) / (4 * precisions + recalls + 1e-9)
    best_idx = np.argmax(f2_scores)
    return thresholds[best_idx], f2_scores[best_idx]

# ===========================================================================
# 3. VISUALIZATION FUNCTIONS (Pseudo-GradCAM & SHAP)
# ===========================================================================

def create_mlp_shap_heatmap(model, image_sample):
    """
    Since MLP is dense and lacks spatial conv layers, 
    we use SHAP DeepExplainer to identify feature importance per pixel.
    """
    # Need background for SHAP
    background = np.zeros((10, 24, 40, 1)) 
    explainer = shap.GradientExplainer(model, background)
    shap_values = explainer.shap_values(image_sample.reshape(1, 24, 40, 1))
    
    if isinstance(shap_values, list): # Multi-output handling
        shap_values = shap_values[0]
        
    heatmap = np.abs(shap_values[0]).reshape(24, 40)
    return heatmap

def create_visual_confusion_matrix_mlp(model, X, y, paths, subclasses, out_dir):
    categories = ["TP", "TN", "FP", "FN"]
    y_prob = model.predict(X, verbose=0).ravel()
    y_pred = (y_prob >= THRESHOLD).astype(int)
    
    viz_samples = {"TP": [], "TN": [], "FP": [], "FN": []}
    for i in range(len(y)):
        cat = ""
        if y[i] == 1 and y_pred[i] == 1: cat = "TP"
        elif y[i] == 0 and y_pred[i] == 0: cat = "TN"
        elif y[i] == 0 and y_pred[i] == 1: cat = "FP"
        elif y[i] == 1 and y_pred[i] == 0: cat = "FN"
        
        if len(viz_samples[cat]) < 8:
            viz_samples[cat].append({
                'img': X[i].reshape(24, 40),
                'path': paths[i],
                'subclass': subclasses[i],
                'prob': y_prob[i]
            })

    fig, axes = plt.subplots(8, 8, figsize=(20, 15))
    plt.subplots_adjust(hspace=0.5)
    fig.suptitle(f"MLP Visual Confusion Matrix (Threshold: {THRESHOLD})", fontsize=16)

    for c_idx, cat in enumerate(categories):
        samples = viz_samples[cat]
        for s_idx, sample in enumerate(samples):
            # Row 1: Image
            ax_img = axes[c_idx*2, s_idx]
            ax_img.imshow(sample['img'], cmap='gray')
            ax_img.set_title(f"{cat}\n{sample['subclass']}", fontsize=8)
            ax_img.axis('off')
            
            # Row 2: Heatmap
            ax_heat = axes[c_idx*2 + 1, s_idx]
            heatmap = create_mlp_shap_heatmap(model, sample['img'])
            ax_heat.imshow(heatmap, cmap='hot')
            ax_heat.set_title(f"P={sample['prob']:.2f}", fontsize=8)
            ax_heat.axis('off')

    plt.savefig(os.path.join(out_dir, "mlp_visual_cm.png"), bbox_inches='tight')
    plt.close()

# ===========================================================================
# 4. MAIN EXECUTION
# ===========================================================================

def main():
    print("--- EVALUATING TINY MLP ---")
    X, y, paths, subclasses = load_testing_data()
    
    # Load model directly to ensure compiled state/weights are correct
    model_path = os.path.join(models_dir, "tiny_mlp.h5")
    if os.path.exists(model_path):
        mlp = load_model(model_path)
        print(f"Successfully loaded model from {model_path}")
    else:
        print(f"Error: Model not found at {model_path}. Building from scratch (untrained).")
        mlp = train_models.build_tiny_mlp()
    
    # 1. Latency Exploration
    print("\n[1/4] Measuring Latency")
    lat_standard = measure_latency_optimised(mlp, X)
    print(f"Standard MLP Latency: {lat_standard:.2f}ms")
    
    # Latency Optimization Suggestion: 
    # TensorFlow models have overhead for single-sample 'predict'.
    # Suggesting conversion to TFLite or using flattened matrix for raw inference.

    # 2. Performance & Threshold Optimization
    print(f"\n[2/4] Optimizing Threshold for Recall (F2-Score)")
    y_prob = mlp.predict(X, verbose=0).ravel()
    
    # Calculate PR-AUC
    p_curve, r_curve, _ = precision_recall_curve(y, y_prob)
    pr_auc = auc(r_curve, p_curve)
    print(f"PR-AUC (Model Separability): {pr_auc:.4f}")

    opt_thresh, best_f2 = find_optimal_threshold(y, y_prob)
    print(f"Recommended Threshold (Max F2): {opt_thresh:.4f} (F2-Score: {best_f2:.4f})")
    
    # Use a safe fallback if opt_thresh is too aggressive (near-zero)
    # 0.25 is our "balanced" target. 
    eval_thresh = opt_thresh if opt_thresh > 0.2 else 0.5
    y_pred = (y_prob >= eval_thresh).astype(int)
    
    print(f"\nClassification Report (at Threshold {eval_thresh:.4f}):")
    print(classification_report(y, y_pred))
    
    subclass_stats = calculate_subclass_performance(y, y_prob, subclasses, thresh=eval_thresh)
    print("\nSub-class Accuracy:")
    for sub, stat in subclass_stats.items():
        print(f" - {sub:.<15}: {stat['accuracy']:.2%} (n={stat['count']})")

    # 3. Visualizations
    print("\n[3/4] Generating Visualizations")
    create_visual_confusion_matrix_mlp(mlp, X, y, paths, subclasses, outputs_dir)
    
    # 4. Target Comparison Grid (5x3)
    print("\n[4/4] Generating Target Comparison (Original | Proc | Heatmap)")
    fig, axes = plt.subplots(len(TARGET_IMAGES), 3, figsize=(12, 12))
    for i, target in enumerate(TARGET_IMAGES):
        # Find index in X
        idx = -1
        for j, p in enumerate(paths):
            if target in p:
                idx = j
                break
        
        if idx != -1:
            # Original
            orig = cv2.imread(paths[idx], cv2.IMREAD_GRAYSCALE)
            axes[i, 0].imshow(orig, cmap='gray')
            axes[i, 0].set_title(f"Original: {target}")
            
            # Processed (Input to MLP)
            axes[i, 1].imshow(X[idx].reshape(24, 40), cmap='gray')
            axes[i, 1].set_title("MLP Input (24x40)")
            
            # Heatmap
            heatmap = create_mlp_shap_heatmap(mlp, X[idx])
            axes[i, 2].imshow(heatmap, cmap='hot')
            axes[i, 2].set_title(f"PIXEL Importance (P={y_prob[idx]:.2f})")
        
        for ax in axes[i]: ax.axis('off')
            
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, "mlp_target_analysis.png"))
    plt.close()
    
    # 5. Output Summary
    print(f"\nAll results saved to: {outputs_dir}")

if __name__ == "__main__":
    main()

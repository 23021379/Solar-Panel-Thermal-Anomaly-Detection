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
from tensorflow.keras.models import load_model
import importlib.util

# ===========================================================================
# 1. SETUP & CONFIGURATION
# ===========================================================================

for gpu in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(gpu, True)


base_dir = os.path.dirname(os.path.abspath(__file__))
models_dir = os.path.join(base_dir, "models")
outputs_dir = os.path.join(base_dir, "validation_results", "MLP_Comparison")
os.makedirs(outputs_dir, exist_ok=True)

# Dataset Paths
test_csv = os.path.join(base_dir, "data_splits", "test.csv")
metadata_path = os.path.join(base_dir, "module_metadata.json")

# TARGETS
TARGET_IMAGES = ["0.jpg", "6.jpg", "8798.jpg", "6975.jpg", "19693.jpg"]
THRESHOLD = 0.5 

# Load Metadata
if os.path.exists(metadata_path):
    with open(metadata_path, 'r') as f:
        METADATA = json.load(f)
else:
    METADATA = {}

def load_testing_data():
    """
    40x24 resolution prioritised to maintain the native sensor aspect ratio while 
    reducing the input dimensionality for MLP optimisation.
    """
    df = pd.read_csv(test_csv)
    features, labels, paths, subclasses = [], [], [], []
    
    for _, row in df.iterrows():
        img_id = os.path.basename(row["image_filepath"])
        abs_path = os.path.join(base_dir, "images", img_id)
        img = cv2.imread(abs_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            processed = cv2.resize(img, (40, 24)).astype(np.float32) / 255.0
            features.append(processed.reshape(24, 40, 1))
            labels.append(row["label"])
            paths.append(abs_path)
            subclasses.append(METADATA.get(os.path.splitext(img_id)[0], {}).get("anomaly_class", "Unknown"))
            
    return np.array(features), np.array(labels), paths, subclasses

def find_optimal_threshold(y_true, y_prob):
    """
    Calculates the decision boundary that optimises the F2-Score.
    Recall is prioritised over Precision to mitigate the risk of missed thermal 
    anomalies.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f2_scores = (5 * precisions * recalls) / (4 * precisions + recalls + 1e-9)
    best_idx = np.argmax(f2_scores)
    return thresholds[best_idx], f2_scores[best_idx]

def measure_latency(predict_fn, dummy_input, num_passes=500):
    """Wall-clock average over num_passes inference calls (ms)."""
    predict_fn(dummy_input)          # warm-up
    t0 = time.perf_counter()
    for _ in range(num_passes):
        predict_fn(dummy_input)
    return ((time.perf_counter() - t0) / num_passes) * 1000.0

def get_file_size_mb(file_path):
    """Get file size in Megabytes."""
    return os.path.getsize(file_path) / (1024 * 1024)

def create_mlp_shap_heatmap(model, image_sample):
    """
    Generates pixel-level saliency maps using SHAP GradientExplainer.
    Zero-intensity background utilised as a baseline to isolate the contribution 
    of thermal gradients to the final classification probability.
    """
    background = np.zeros((10, 24, 40, 1)) 
    explainer = shap.GradientExplainer(model, background)
    shap_values = explainer.shap_values(image_sample.reshape(1, 24, 40, 1))
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    heatmap = np.abs(shap_values[0]).reshape(24, 40)
    return heatmap

def create_visual_confusion_matrix_mlp(model, model_name, X, y, paths, subclasses, out_dir, thresh=0.5):
    categories = ["TP", "TN", "FP", "FN"]
    y_prob = model.predict(X, verbose=0).ravel()
    y_pred = (y_prob >= thresh).astype(int)
    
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
    fig.suptitle(f"MLP Visual Confusion Matrix: {model_name} (Threshold: {thresh:.2f})", fontsize=16)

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

    plt.savefig(os.path.join(out_dir, f"mlp_visual_cm_{model_name.replace(' ', '_')}.png"), bbox_inches='tight')
    plt.close()

def evaluate_single_model(model_name, model_file, X, y, paths, subclasses):
    print(f"\n>>> Evaluating {model_name}")
    model_path = os.path.join(models_dir, model_file)
    if not os.path.exists(model_path):
        print(f"Skipping {model_name}, file not found: {model_path}")
        return None
    
    model = load_model(model_path)
    
    # Measure Latency
    latency = measure_latency(lambda x: model.predict(x, verbose=0), X[:1])
    # Measure Size
    size_mb = get_file_size_mb(model_path)
    
    y_prob = model.predict(X, verbose=0).ravel()
    
    # Threshold Tuning
    opt_thresh, _ = find_optimal_threshold(y, y_prob)
    # Use 0.5 as comparison baseline or opt if too low
    eval_thresh = opt_thresh if opt_thresh > 0.2 else THRESHOLD
    y_pred = (y_prob >= eval_thresh).astype(int)
    
    report = classification_report(y, y_pred, output_dict=True)
    p_curve, r_curve, _ = precision_recall_curve(y, y_prob)
    pr_auc = auc(r_curve, p_curve)
    
    print(f"  PR-AUC: {pr_auc:.4f} | Optimal Thresh: {opt_thresh:.4f}")
    print(f"  Recall (1): {report['1']['recall']:.2f} | Precision (1): {report['1']['precision']:.2f}")
    
    # 1. Visual Confusion Matrix (Thresh-aware)
    print(f"  Generating Visual CM for {model_name}")
    create_visual_confusion_matrix_mlp(model, model_name, X, y, paths, subclasses, outputs_dir, thresh=eval_thresh)

    # 2. Visual Target Analysis for this variant
    print(f"  Generating Target Analysis for {model_name}")
    fig, axes = plt.subplots(len(TARGET_IMAGES), 3, figsize=(12, 12))
    fig.suptitle(f"Target Analysis: {model_name} (Thresh={eval_thresh:.2f})")
    for i, target in enumerate(TARGET_IMAGES):
        idx = -1
        for j, p in enumerate(paths):
            if target in p:
                idx = j
                break
        if idx != -1:
            orig = cv2.imread(paths[idx], cv2.IMREAD_GRAYSCALE)
            axes[i, 0].imshow(orig, cmap='gray')
            axes[i, 1].imshow(X[idx].reshape(24, 40), cmap='gray')
            heatmap = create_mlp_shap_heatmap(model, X[idx])
            axes[i, 2].imshow(heatmap, cmap='hot')
            axes[i, 2].set_title(f"Prob: {y_prob[idx]:.2f}")
        for ax in axes[i]: ax.axis('off')
    
    analysis_name = f"mlp_target_analysis_{model_name.replace(' ', '_')}.png"
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, analysis_name))
    plt.close()
    
    return {
        "model": model_name,
        "pr_auc": pr_auc,
        "recall_1": report['1']['recall'],
        "precision_1": report['1']['precision'],
        "accuracy": report['accuracy'],
        "opt_thresh": opt_thresh,
        "latency_ms": latency,
        "size_mb": size_mb
    }

def main():
    X, y, paths, subclasses = load_testing_data()
    
    variants = [
        ("Base", "tiny_mlp.h5"),
        ("Weighted", "tiny_mlp_w.h5"),
        ("L2", "tiny_mlp_l2.h5")
    ]
    
    results = []
    for name, file in variants:
        res = evaluate_single_model(name, file, X, y, paths, subclasses)
        if res: results.append(res)
    
    # Save comparison table
    if results:
        df_res = pd.DataFrame(results)
        df_res.to_csv(os.path.join(outputs_dir, "mlp_comparison.csv"), index=False)
        print("\n" + "="*30)
        print("MLP COMPARISON SUMMARY")
        print("="*30)
        print(df_res.sort_values("accuracy", ascending=False).to_string(index=False))

if __name__ == "__main__":
    main()

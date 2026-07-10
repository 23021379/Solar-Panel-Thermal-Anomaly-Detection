import os
import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix
import lightgbm as lgb
import time
import shutil
import shap
import json
import matplotlib.pyplot as plt

base_dir = os.path.dirname(os.path.abspath(__file__))
train_csv_path = os.path.join(base_dir, "data_splits", "train.csv")
test_csv_path = os.path.join(base_dir, "data_splits", "test.csv")
preprocessed_dir = os.path.join(base_dir, "images_preprocessed")

# Global metadata for subclass labeling
with open(os.path.join(base_dir, "module_metadata.json"), 'r') as f:
    METADATA = json.load(f)

TARGET_IMAGES = ["0.jpg", "6.jpg", "8798.jpg", "6975.jpg", "19693.jpg"]
TARGET_METHODS = ["baseline", "clahe", "histeq", "minmax", "gamma_1.5", "gamma_2.0", "laplacian", "sobel", "sigmoid", "tophat"]

# Cache to store [image, kmeans_heatmap, lgbm_heatmap] per image per method
COMPARISON_CACHE = {img_id: {} for img_id in TARGET_IMAGES}

def apply_clahe(img):
    """Contrast Limited Adaptive Hist. Equalisation to enhance local thermal gradients without over-amplifying noise."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridsize=(8, 8))
    return clahe.apply(img)

def apply_gamma(img, gamma):
    """Gamma correction prioritised to shift the dynamic range, exposing features in high-intensity thermal hotspots."""
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(img, table)

def apply_histeq(img):
    return cv2.equaliseHist(img)

def apply_minmax(img):
    return cv2.normalise(img, None, 0, 255, cv2.NORM_MINMAX)

def apply_laplacian(img):
    blur = cv2.GaussianBlur(img, (3, 3), 0)
    lap = cv2.Laplacian(blur, cv2.CV_64F)
    edges = cv2.convertScaleAbs(lap)
    edges = cv2.normalise(edges, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    cv2.imwrite(os.path.join(base_dir, "example_laplacian.jpg"), edges)
    return cv2.addWeighted(img, 0.7, edges, 0.3, 0)

def apply_sobel(img):
    sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    mag = cv2.magnitude(sobelx, sobely)
    edges = cv2.normalise(mag, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    cv2.imwrite(os.path.join(base_dir, "example_sobel.jpg"), edges)
    return cv2.addWeighted(img, 0.7, edges, 0.3, 0)

def apply_sigmoid(img):
    median = np.median(img)
    x = (img.astype(float) - median) / 64.0
    gain = 4.0
    sigmoid = 1.0 / (1.0 + np.exp(-x * gain))
    return (sigmoid * 255).astype(np.uint8)

def apply_tophat(img):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    
    tophat = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)
    cv2.imwrite(os.path.join(base_dir, "example_tophat.jpg"), tophat)
    return cv2.addWeighted(img, 0.6, tophat, 0.4, 0)

def apply_cubic(img):
    # Normalise 0-255 to -1.0 to +1.0
    x = np.arange(0, 256)
    x_norm = (x - 128.0) / 128.0
    
    # Apply cubic curve (preserves sign)
    y_norm = x_norm ** 3
    
    # Denormalise back to 0-255
    table = np.clip((y_norm * 128.0) + 128.0, 0, 255).astype("uint8")
    return cv2.LUT(img, table)

def apply_square(img):
    # Normalise 0-255 to -1.0 to +1.0
    x = np.arange(0, 256)
    x_norm = (x - 128.0) / 128.0
    
    # Apply square curve (creates a U-shape parabola)
    y_norm = x_norm ** 2
    
    # Denormalise 0.0-1.0 back to 0-255
    table = np.clip(y_norm * 255.0, 0, 255).astype("uint8")
    return cv2.LUT(img, table)

preprocessing_methods = {
    "baseline": lambda x: x,
    "clahe": apply_clahe,
    "gamma_1.5": lambda x: apply_gamma(x, 1.5),
    "gamma_2.0": lambda x: apply_gamma(x, 2.0),
    "histeq": apply_histeq,
    "minmax": apply_minmax,
    "laplacian": apply_laplacian,
    "sobel": apply_sobel,
    "sigmoid": apply_sigmoid,
    "tophat": apply_tophat,
    "cubic": apply_cubic,
    "square": apply_square
}

def create_preprocessed_images():
    print("Creating preprocessed image folders")
    os.makedirs(preprocessed_dir, exist_ok=True)
    df = pd.concat([pd.read_csv(train_csv_path), pd.read_csv(test_csv_path)])
    unique_images = df["image_filepath"].unique()

    for method_name, method_func in preprocessing_methods.items():
        method_dir = os.path.join(preprocessed_dir, method_name)
        os.makedirs(method_dir, exist_ok=True)
        print(f"Processing for {method_name}")
        
        for img_rel_path in unique_images:
            img_basename = os.path.basename(img_rel_path)
            orig_path = os.path.join(base_dir, img_rel_path)
            if not os.path.exists(orig_path): continue
            
            out_path = os.path.join(method_dir, img_basename)
            if os.path.exists(out_path): continue
                
            img = cv2.imread(orig_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img_proc = method_func(img)
                cv2.imwrite(out_path, img_proc)

def load_data(csv_path, method_name, max_samples=None):
    df = pd.read_csv(csv_path)
    if max_samples:
        df = df.sample(n=min(max_samples, len(df)), random_state=42)
    features, labels, paths = [], [], []
    method_dir = os.path.join(preprocessed_dir, method_name)
    for _, row in df.iterrows():
        img_path = os.path.join(method_dir, os.path.basename(row["image_filepath"]))
        if not os.path.exists(img_path): continue
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            features.append(cv2.resize(img, (40, 24)).flatten())
            labels.append(row["label"])
            paths.append(img_path)
    return np.array(features, dtype=np.float64), np.array(labels, dtype=np.int32), paths

def create_visual_confusion_matrix(method_name, model_name, results_data, threshold=0.5):
    """
    Creates a single large visualization showing actual images and their heatmaps
    for TP, TN, FP, FN categories.
    """
    categories = ["TP", "TN", "FP", "FN"]
    cols = 8 # Number of instances per category to show
    
    # Each module shows: [Original, Heatmap]
    # So for each category we need 2 rows of 'cols' images
    fig, axes = plt.subplots(len(categories) * 2, cols, figsize=(20, 15))
    plt.subplots_adjust(hspace=0.4, wspace=0.1)
    
    title_model = f"{model_name} (Thresh: {threshold})" if "LightGBM" in model_name else model_name
    fig.suptitle(f"Visual Confusion Matrix: {method_name} | {title_model}\n(Top: Original | Bottom: Heatmap)", fontsize=16)

    for cat_idx, cat in enumerate(categories):
        samples = results_data.get(cat, [])
        row_orig = cat_idx * 2
        row_heat = cat_idx * 2 + 1
        
        # Label the category on the left
        axes[row_orig, 0].set_ylabel(cat, rotation=0, size='large', labelpad=40, fontweight='bold', 
                                    color={'TP':'green', 'TN':'navy', 'FP':'orange', 'FN':'red'}[cat])

        for i in range(cols):
            ax_orig = axes[row_orig, i]
            ax_heat = axes[row_heat, i]
            
            if i < len(samples):
                sample = samples[i]
                img_path = sample['path']
                heatmap = sample['heatmap']
                subclass = sample['subclass']
                prob = sample.get('prob', None)

                # Load and show original
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                ax_orig.imshow(img, cmap='gray')
                label = f"{subclass}"
                if prob is not None:
                    label += f"\nP:{prob:.2f}"
                ax_orig.set_title(label, fontsize=8)
                
                # Show heatmap
                # For KMeans we used 'hot', for SHAP we use 'coolwarm'
                cmap = "coolwarm" if "LightGBM" in model_name else "hot"
                if "LightGBM" in model_name:
                    vmax = np.max(np.abs(heatmap)) + 1e-9
                    ax_heat.imshow(heatmap, cmap=cmap, vmin=-vmax, vmax=vmax)
                else:
                    ax_heat.imshow(heatmap, cmap=cmap)
            
            ax_orig.axis('off')
            ax_heat.axis('off')

    output_path = os.path.join(base_dir, "validation_results", "heatmaps", method_name, f"{model_name}_matrix.png")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Visual Matrix saved -> {output_path}")

def create_comparative_visualizations():
    """
    Creates a single massive horizontal comparative grid for specific images.
    5 Rows (TARGET_IMAGES), 31 Columns (Original + 10 methods * 3 items).
    Dimensions: 5 rows x 31 columns.
    """
    print("\nGenerating GLOBAL Comparative Grid (5x31)")
    
    num_rows = len(TARGET_IMAGES)
    num_cols = 1 + (len(TARGET_METHODS) * 3) # 1 Original + 30 (10 pairs of 3)
    
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(60, num_rows * 3))
    plt.subplots_adjust(hspace=0.4, wspace=0.1)
    
    for r_idx, img_id in enumerate(TARGET_IMAGES):
        if not COMPARISON_CACHE[img_id]:
            print(f"No data for {img_id}. Filling with placeholders.")
            for c in range(num_cols):
                axes[r_idx, c].text(0.5, 0.5, "No Data", ha='center')
                axes[r_idx, c].axis('off')
            continue
            
        # 1. Show Original in column 0
        orig_path = os.path.join(base_dir, "images", img_id)
        img_orig = cv2.imread(orig_path, cv2.IMREAD_GRAYSCALE)
        
        # Fallback if original missing from images/
        if img_orig is None:
            if "baseline" in COMPARISON_CACHE[img_id]:
                img_orig = COMPARISON_CACHE[img_id]["baseline"]["img"]
        
        subclass = METADATA.get(os.path.splitext(img_id)[0], {}).get("anomaly_class", "Unknown")
        
        ax = axes[r_idx, 0]
        if img_orig is not None:
            ax.imshow(img_orig, cmap='gray')
        ax.set_title(f"{img_id}\n{subclass}", fontsize=10, fontweight='bold')
        ax.axis('off')
        
        # Method items start at column 1
        c_idx = 1
        for method in TARGET_METHODS:
            data = COMPARISON_CACHE[img_id].get(method)
            
            if not data or data['img'] is None:
                for _ in range(3):
                    axes[r_idx, c_idx].text(0.5, 0.5, f"Missing\n{method}", ha='center', fontsize=8)
                    axes[r_idx, c_idx].axis('off')
                    c_idx += 1
                continue
                
            # A. Processed Image
            axes[r_idx, c_idx].imshow(data['img'], cmap='gray')
            axes[r_idx, c_idx].set_title(method, fontsize=9)
            axes[r_idx, c_idx].axis('off')
            c_idx += 1
            
            # B. KMeans Heatmap
            if data['km_heat'] is not None:
                axes[r_idx, c_idx].imshow(data['km_heat'], cmap='hot')
                axes[r_idx, c_idx].set_title(f"KM", fontsize=8)
            else:
                axes[r_idx, c_idx].text(0.5, 0.5, "No KM", ha='center', fontsize=8)
            axes[r_idx, c_idx].axis('off')
            c_idx += 1
            
            # C. LGBM Heatmap
            if data['lgbm_heat'] is not None:
                vmax = np.max(np.abs(data['lgbm_heat'])) + 1e-9
                axes[r_idx, c_idx].imshow(data['lgbm_heat'], cmap='coolwarm', vmin=-vmax, vmax=vmax)
                axes[r_idx, c_idx].set_title(f"LGBM", fontsize=8)
            else:
                axes[r_idx, c_idx].text(0.5, 0.5, "No LGBM", ha='center', fontsize=8)
            axes[r_idx, c_idx].axis('off')
            c_idx += 1
            
    out_path = os.path.join(base_dir, "validation_results", "GLOBAL_COMPARISON_5x31.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, bbox_inches='tight', dpi=120)
    plt.close()
    print(f"GLOBAL Comparative Grid saved -> {out_path}")


def save_validation_samples(X_test, y_true, y_pred, probs, paths, method_name, model, model_name, max_samples=20):
    val_dir = os.path.join(base_dir, "validation_results", method_name, model_name)
    heat_dir = os.path.join(base_dir, "validation_results", "heatmaps", method_name, model_name)
    categories = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
    
    # Data for the visual matrix
    viz_data = {"TP": [], "TN": [], "FP": [], "FN": []}
    
    for cat in categories.keys():
        os.makedirs(os.path.join(val_dir, cat), exist_ok=True)
        os.makedirs(os.path.join(heat_dir, cat), exist_ok=True)

    explainer = None
    if "LightGBM" in model_name:
        explainer = shap.TreeExplainer(model)
        
    for i, (true_label, pred_label, path) in enumerate(zip(y_true, y_pred, paths)):
        img_name = os.path.basename(path)
        img_id_with_ext = img_name
        
        # Check if this is a target image for comparative visualization
        # RELAXING MATCH: Check if img_id_with_ext is IN target list or if target list name exists in path
        is_target = any(target in path for target in TARGET_IMAGES) and method_name in TARGET_METHODS
        
        # If we found it, ensure we use the canonical TARGET_IMAGES key for the cache
        actual_target_key = None
        if is_target:
            for target in TARGET_IMAGES:
                if target in path:
                    actual_target_key = target
                    break

        if true_label == 1 and pred_label == 1: cat = "TP"
        elif true_label == 0 and pred_label == 1: cat = "FP"
        elif true_label == 0 and pred_label == 0: cat = "TN"
        elif true_label == 1 and pred_label == 0: cat = "FN"
        
        # Get subclass from metadata
        img_id = os.path.splitext(img_name)[0]
        subclass = METADATA.get(img_id, {}).get("anomaly_class", "Unknown")

        # Process if it's a target for comparison OR we need more validation samples
        if is_target or categories[cat] < max_samples:
            heatmap_arr = None
            if model_name == "KMeans":
                centroid = model.cluster_centers_[pred_label]
                heatmap_arr = np.abs(X_test[i] - centroid).reshape((24, 40))
            elif "LightGBM" in model_name:
                # Compute SHAP value
                shap_val = explainer.shap_values(X_test[i:i+1])
                if isinstance(shap_val, list):
                    shap_val = shap_val[1]
                heatmap_arr = shap_val.reshape((24, 40))

            # Store in cache if target
            if is_target and actual_target_key:
                if method_name not in COMPARISON_CACHE[actual_target_key]:
                    COMPARISON_CACHE[actual_target_key][method_name] = {'img': None, 'km_heat': None, 'lgbm_heat': None}
                
                # We need the processed image
                img_proc = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                COMPARISON_CACHE[actual_target_key][method_name]['img'] = img_proc
                
                if model_name == "KMeans":
                    COMPARISON_CACHE[actual_target_key][method_name]['km_heat'] = heatmap_arr
                elif model_name == "LightGBM": # Only use the "Standard" LightGBM for the comparison
                    COMPARISON_CACHE[actual_target_key][method_name]['lgbm_heat'] = heatmap_arr

            # Standard saving logic
            if categories[cat] < max_samples:
                shutil.copy(path, os.path.join(val_dir, cat, img_name))
                heatmap_path = os.path.join(heat_dir, cat, img_name)
                if heatmap_arr is not None:
                    if model_name == "KMeans":
                        plt.imsave(heatmap_path, heatmap_arr, cmap="hot")
                    elif "LightGBM" in model_name:
                        vmax = np.max(np.abs(heatmap_arr)) + 1e-9
                        plt.imsave(heatmap_path, heatmap_arr, cmap="coolwarm", vmin=-vmax, vmax=vmax)
            
                if heatmap_arr is not None:
                    viz_data[cat].append({
                        'path': path,
                        'heatmap': heatmap_arr,
                        'subclass': subclass,
                        'prob': probs[i] if probs is not None else None
                    })
                categories[cat] += 1
            
        if all(count >= max_samples for count in categories.values()) and not is_target:
            # We only break if we don't care about targets anymore 
            # but targets might appear later in the set.
            # To be safe, we might want to continue if is_target could still happen.
            pass
    
    # Produce the matrix for original models
    if model_name in ["KMeans", "LightGBM"]:
        create_visual_confusion_matrix(method_name, model_name, viz_data)

def main():
    create_preprocessed_images()
    results = []
    for method_name in preprocessing_methods.keys():
        print(f"\n--- Evaluating Method: {method_name} ---")
        X_train, y_train, _ = load_data(train_csv_path, method_name, max_samples=20000)
        X_test, y_test, test_paths = load_data(test_csv_path, method_name)
        if len(X_train) == 0: continue
            
        print("Training KMeans")
        start_train = time.time()
        kmeans = KMeans(n_clusters=2, random_state=42).fit(X_train)
        start_inf = time.time()
        preds_kmeans = kmeans.predict(X_test)
        inf_time_kmeans = (time.time() - start_inf) / len(X_test) * 1000
        if accuracy_score(y_test, 1 - preds_kmeans) > accuracy_score(y_test, preds_kmeans):
            preds_kmeans = 1 - preds_kmeans
            
        tn_k, fp_k, fn_k, tp_k = confusion_matrix(y_test, preds_kmeans).ravel()
        print(f"KMeans Matrix    -> TP: {tp_k:4d} | FP: {fp_k:4d} | TN: {tn_k:4d} | FN: {fn_k:4d}")
        save_validation_samples(X_test, y_test, preds_kmeans, None, test_paths, method_name, kmeans, "KMeans", max_samples=20)
            
        print("Training LightGBM")
        lgbm = lgb.LGBMClassifier(random_state=42).fit(X_train, y_train)
        start_inf = time.time()
        probs_lgbm = lgbm.predict_proba(X_test)[:, 1]
        preds_lgbm = (probs_lgbm >= 0.5).astype(int)
        inf_time_lgbm = (time.time() - start_inf) / len(X_test) * 1000
        
        tn_l, fp_l, fn_l, tp_l = confusion_matrix(y_test, preds_lgbm).ravel()
        print(f"LightGBM Matrix  -> TP: {tp_l:4d} | FP: {fp_l:4d} | TN: {tn_l:4d} | FN: {fn_l:4d}")
        save_validation_samples(X_test, y_test, preds_lgbm, probs_lgbm, test_paths, method_name, lgbm, "LightGBM", max_samples=20)

        print("Testing LightGBM (Custom Threshold 0.25)")
        preds_lgbm_t = (probs_lgbm >= 0.25).astype(int)
        tn_lt, fp_lt, fn_lt, tp_lt = confusion_matrix(y_test, preds_lgbm_t).ravel()
        print(f"LightGBM (T) Matrix-> TP: {tp_lt:4d} | FP: {fp_lt:4d} | TN: {tn_lt:4d} | FN: {fn_lt:4d}")
        save_validation_samples(X_test, y_test, preds_lgbm_t, probs_lgbm, test_paths, method_name, lgbm, "LightGBM_T", max_samples=20)

        print("Training LightGBM (Weighted)")
        lgbm_w = lgb.LGBMClassifier(random_state=42, scale_pos_weight=3.0).fit(X_train, y_train)
        probs_lgbm_w = lgbm_w.predict_proba(X_test)[:, 1]
        preds_lgbm_w = (probs_lgbm_w >= 0.5).astype(int)
        tn_lw, fp_lw, fn_lw, tp_lw = confusion_matrix(y_test, preds_lgbm_w).ravel()
        print(f"LightGBM (W) Matrix-> TP: {tp_lw:4d} | FP: {fp_lw:4d} | TN: {tn_lw:4d} | FN: {fn_lw:4d}")
        save_validation_samples(X_test, y_test, preds_lgbm_w, probs_lgbm_w, test_paths, method_name, lgbm_w, "LightGBM_W", max_samples=20)

        print("Training LightGBM (Logloss)")
        lgbm_log = lgb.LGBMClassifier(random_state=42, objective='binary', metric='binary_logloss').fit(X_train, y_train)
        probs_lgbm_log = lgbm_log.predict_proba(X_test)[:, 1]
        preds_lgbm_log = (probs_lgbm_log >= 0.5).astype(int)
        tn_log, fp_log, fn_log, tp_log = confusion_matrix(y_test, preds_lgbm_log).ravel()
        print(f"LightGBM (Log) Matrix-> TP: {tp_log:4d} | FP: {fp_log:4d} | TN: {tn_log:4d} | FN: {fn_log:4d}")
        save_validation_samples(X_test, y_test, preds_lgbm_log, probs_lgbm_log, test_paths, method_name, lgbm_log, "LightGBM_Log", max_samples=20)
        
        print("Training LightGBM (Large)")
        lgbm_large = lgb.LGBMClassifier(random_state=42, max_bin=960, num_leaves=127, n_estimators=300).fit(X_train, y_train)
        start_inf = time.time()
        probs_lgbm_large = lgbm_large.predict_proba(X_test)[:, 1]
        preds_lgbm_large = (probs_lgbm_large >= 0.5).astype(int)
        inf_time_lgbm_large = (time.time() - start_inf) / len(X_test) * 1000
        
        tn_ll, fp_ll, fn_ll, tp_ll = confusion_matrix(y_test, preds_lgbm_large).ravel()
        print(f"LightGBM (L) Matrix-> TP: {tp_ll:4d} | FP: {fp_ll:4d} | TN: {tn_ll:4d} | FN: {fn_ll:4d}")
        save_validation_samples(X_test, y_test, preds_lgbm_large, probs_lgbm_large, test_paths, method_name, lgbm_large, "LightGBM_Large", max_samples=20)

        print("Testing LightGBM (Large) (Custom Threshold 0.25)")
        preds_lgbm_large_t = (probs_lgbm_large >= 0.25).astype(int)
        tn_llt, fp_llt, fn_llt, tp_llt = confusion_matrix(y_test, preds_lgbm_large_t).ravel()
        print(f"LightGBM (L+T) Matrix-> TP: {tp_llt:4d} | FP: {fp_llt:4d} | TN: {tn_llt:4d} | FN: {fn_llt:4d}")
        save_validation_samples(X_test, y_test, preds_lgbm_large_t, probs_lgbm_large, test_paths, method_name, lgbm_large, "LightGBM_Large_T", max_samples=20)

        print("Training LightGBM (Large) (Weighted)")
        lgbm_large_w = lgb.LGBMClassifier(random_state=42, max_bin=960, num_leaves=127, n_estimators=300, scale_pos_weight=3.0).fit(X_train, y_train)
        probs_lgbm_large_w = lgbm_large_w.predict_proba(X_test)[:, 1]
        preds_lgbm_large_w = (probs_lgbm_large_w >= 0.5).astype(int)
        tn_llw, fp_llw, fn_llw, tp_llw = confusion_matrix(y_test, preds_lgbm_large_w).ravel()
        print(f"LightGBM (L+W) Matrix-> TP: {tp_llw:4d} | FP: {fp_llw:4d} | TN: {tn_llw:4d} | FN: {fn_llw:4d}")
        save_validation_samples(X_test, y_test, preds_lgbm_large_w, probs_lgbm_large_w, test_paths, method_name, lgbm_large_w, "LightGBM_Large_W", max_samples=20)

        print("Training LightGBM (Large+Logloss)")
        lgbm_large_log = lgb.LGBMClassifier(random_state=42, max_bin=960, num_leaves=127, n_estimators=300, objective='binary', metric='binary_logloss').fit(X_train, y_train)
        probs_lgbm_large_log = lgbm_large_log.predict_proba(X_test)[:, 1]
        preds_lgbm_large_log = (probs_lgbm_large_log >= 0.5).astype(int)
        tn_llog, fp_llog, fn_llog, tp_llog = confusion_matrix(y_test, preds_lgbm_large_log).ravel()
        print(f"LightGBM (L+Log) Matrix-> TP: {tp_llog:4d} | FP: {fp_llog:4d} | TN: {tn_llog:4d} | FN: {fn_llog:4d}")
        save_validation_samples(X_test, y_test, preds_lgbm_large_log, probs_lgbm_large_log, test_paths, method_name, lgbm_large_log, "LightGBM_Large_Log", max_samples=20)
        
        results.append({"Method": method_name, "Model": "KMeans", "Latency (ms)": f"{inf_time_kmeans:.4f}", "Accuracy": f"{accuracy_score(y_test, preds_kmeans):.4f}", "Recall": f"{recall_score(y_test, preds_kmeans, zero_division=0):.4f}"})
        results.append({"Method": method_name, "Model": "LightGBM", "Latency (ms)": f"{inf_time_lgbm:.4f}", "Accuracy": f"{accuracy_score(y_test, preds_lgbm):.4f}", "Recall": f"{recall_score(y_test, preds_lgbm, zero_division=0):.4f}"})
        results.append({"Method": method_name, "Model": "LightGBM_T", "Latency (ms)": f"{inf_time_lgbm:.4f}", "Accuracy": f"{accuracy_score(y_test, preds_lgbm_t):.4f}", "Recall": f"{recall_score(y_test, preds_lgbm_t, zero_division=0):.4f}"})
        results.append({"Method": method_name, "Model": "LightGBM_W", "Latency (ms)": f"{inf_time_lgbm:.4f}", "Accuracy": f"{accuracy_score(y_test, preds_lgbm_w):.4f}", "Recall": f"{recall_score(y_test, preds_lgbm_w, zero_division=0):.4f}"})
        results.append({"Method": method_name, "Model": "LightGBM_Log", "Latency (ms)": f"{inf_time_lgbm:.4f}", "Accuracy": f"{accuracy_score(y_test, preds_lgbm_log):.4f}", "Recall": f"{recall_score(y_test, preds_lgbm_log, zero_division=0):.4f}"})
        results.append({"Method": method_name, "Model": "LightGBM_L", "Latency (ms)": f"{inf_time_lgbm_large:.4f}", "Accuracy": f"{accuracy_score(y_test, preds_lgbm_large):.4f}", "Recall": f"{recall_score(y_test, preds_lgbm_large, zero_division=0):.4f}"})
        results.append({"Method": method_name, "Model": "LightGBM_L_T", "Latency (ms)": f"{inf_time_lgbm_large:.4f}", "Accuracy": f"{accuracy_score(y_test, preds_lgbm_large_t):.4f}", "Recall": f"{recall_score(y_test, preds_lgbm_large_t, zero_division=0):.4f}"})
        results.append({"Method": method_name, "Model": "LightGBM_L_W", "Latency (ms)": f"{inf_time_lgbm_large:.4f}", "Accuracy": f"{accuracy_score(y_test, preds_lgbm_large_w):.4f}", "Recall": f"{recall_score(y_test, preds_lgbm_large_w, zero_division=0):.4f}"})
        results.append({"Method": method_name, "Model": "LightGBM_L_Log", "Latency (ms)": f"{inf_time_lgbm_large:.4f}", "Accuracy": f"{accuracy_score(y_test, preds_lgbm_large_log):.4f}", "Recall": f"{recall_score(y_test, preds_lgbm_large_log, zero_division=0):.4f}"})

    print("\n" + "="*70)
    print(f"{'Method':<15} | {'Model':<10} | {'Latency (ms)':<12} | {'Accuracy':<10} | {'Recall':<10}")
    print("-" * 70)
    for r in results:
        print(f"{r['Method']:<15} | {r['Model']:<10} | {r['Latency (ms)']:<12} | {r['Accuracy']:<10} | {r['Recall']:<10}")
    print("="*70)

    create_comparative_visualizations()

if __name__ == "__main__": main()

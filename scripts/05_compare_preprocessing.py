import os
import time
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cv2
import tensorflow as tf
import joblib
from sklearn.metrics import (
    precision_recall_curve, auc, recall_score, 
    confusion_matrix, classification_report, accuracy_score, precision_score, f1_score
)
from scipy.spatial.distance import cdist

from dataset_utils import (
    get_dataset,
    load_micro_image,
    load_padded_micro_image,
    load_interpolated_micro_image,
    load_resnet_image,
    load_interpolated_resnet_image,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_size_mb(path):
    return os.path.getsize(path) / (1024 * 1024)


def measure_latency(predict_fn, dummy_input, num_passes=500):
    """
    Quantifies mean inference latency to validate real-time viability for edge deployment.
    500 iterations are executed to average out frequency scaling jitter and thermal 
    throttling noise inherent in modern workstation hardware.
    """
    predict_fn(dummy_input) # Initial warm-up to cache graph execution kernels
    t0 = time.perf_counter()
    for _ in range(num_passes):
        predict_fn(dummy_input)
    return ((time.perf_counter() - t0) / num_passes) * 1000.0


# ---------------------------------------------------------------------------
# Grad-CAM via vanilla backprop (no extra dep beyond TF)
# ---------------------------------------------------------------------------

def gradcam_heatmap(model, img_array, last_conv_name=None):
    """
    Compute a Grad-CAM heatmap for a single image using tf.GradientTape.

    Args:
        model:          Keras model
        img_array:      numpy array shape (1, H, W, C)
        last_conv_name: name of the target Conv2D layer (auto-detected if None)

    Returns:
        heatmap as float32 array in [0, 1], shape (H_conv, W_conv)
    """
    # Auto-detect last Conv2D layer
    if last_conv_name is None:
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_name = layer.name
                break

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_name).output, model.output]
    )

    img_tensor = tf.cast(img_array, tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor)
        loss = predictions[:, 0]   # binary sigmoid output

    # Gradient extraction for targeted localisation of thermal anomalies
    grads = tape.gradient(loss, conv_outputs)           
    # Global Average Pooling of gradients to isolate channel-specific importance
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  

    conv_out = conv_outputs[0]                          
    # Weighted combination of feature maps identifies high-activation spectral regions
    heatmap = conv_out @ pooled_grads[..., tf.newaxis]  
    heatmap = tf.squeeze(heatmap)
    # ReLU utilised to suppress negative gradients, focusing exclusively on additive anomaly features
    heatmap = tf.nn.relu(heatmap)

    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val

    return heatmap.numpy()


def overlay_gradcam(orig_bgr, heatmap, alpha=0.45):
    """Resize heatmap to orig size and blend as JET colourmap."""
    h, w = orig_bgr.shape[:2]
    heat_u8 = np.uint8(255 * heatmap)
    heat_resized = cv2.resize(heat_u8, (w, h))
    coloured = cv2.applyColorMap(heat_resized, cv2.COLORMAP_JET)
    return cv2.addWeighted(orig_bgr, 1 - alpha, coloured, alpha, 0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Force basic "light mode" styling globally
    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'axes.edgecolor': 'black',
        'axes.labelcolor': 'black',
        'xtick.color': 'black',
        'ytick.color': 'black',
        'text.color': 'black',
        'legend.frameon': True,
        'legend.facecolor': 'white',
        'legend.edgecolor': 'black'
    })

    base_dir   = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, 'models')
    data_dir   = os.path.join(base_dir, 'data_splits')
    out_dir    = os.path.join(base_dir, 'outputs', 'preprocessing_comparison')
    os.makedirs(out_dir, exist_ok=True)

    test_csv       = os.path.join(data_dir, 'test.csv')
    df_test        = pd.read_csv(test_csv)
    y_true         = df_test['label'].values
    
    # Pre-calculate sub-class mapping for metrics
    try:
        with open(os.path.join(base_dir, 'module_metadata.json'), 'r') as f:
            import json
            meta = json.load(f)
    except:
        meta = {}
    
    def get_subclass(rel_path):
        key = os.path.splitext(os.path.basename(rel_path))[0]
        return meta.get(key, {}).get('anomaly_class', 'unknown')

    df_test['sub_class'] = df_test['image_filepath'].apply(get_subclass)
    all_subclasses = sorted(df_test['sub_class'].unique())
    
    project_root   = base_dir    # Images are in InfraredSolarModules/images/; base_dir is InfraredSolarModules/

    # -----------------------------------------------------------------------
    # 2. Defintions (Lazy Loading)
    # -----------------------------------------------------------------------
    VARIANTS_CONFIG = [
        # (label, model_file, mode, preprocessing, colour, linestyle)
        ('Micro-CNN     | Native', 'micro_cnn_native.h5', 'micro', 'padding', '#9B5DE5', '-'),
        ('Micro-CNN     | Padding', 'micro_cnn_padded.h5', 'micro', 'padding_224', '#E63946', '-'),
        ('Micro-CNN     | Interp', 'micro_cnn_interp.h5', 'micro', 'interpolation', '#F4A261', '--'),
        ('MobNet-Base   | Padding', 'mobilenetv2_padded.h5', 'resnet', 'padding', '#F15BB5', '-'),
        ('MobNet-Base   | Interp', 'mobilenetv2_interp.h5', 'resnet', 'interpolation', '#FEE440', '--'),
        ('MobNet-Trunc  | Padding', 'mobilenetv2_trunc_padded.h5', 'resnet', 'padding', '#00BBF9', '-'),
        ('MobNet-Trunc  | Interp', 'mobilenetv2_trunc_interp.h5', 'resnet', 'interpolation', '#00F5D4', '--'),
        ('ResNet-Base   | Padding', 'resnet50_base_padded.h5', 'resnet', 'padding', '#2A9D8F', '-'),
        ('ResNet-Base   | Interp', 'resnet50_base_interp.h5', 'resnet', 'interpolation', '#457B9D', '--'),
        ('ResNet-Trunc  | Padding', 'truncated_resnet_padded.h5', 'resnet', 'padding', '#9C89B8', '-'),
        ('ResNet-Trunc  | Interp', 'truncated_resnet_interp.h5', 'resnet', 'interpolation', '#F0A6CA', '--'),
    ]

    # Sequential evaluation prioritised to prevent VRAM fragmentation during multi-model audit
    print("Initialising model performance audit and latency benchmarking...")
    preds = {}
    metrics_summary = []

    for label, model_file, mode, prep, colour, ls in VARIANTS_CONFIG:
        print(f"Benchmarking Variant: {label} (Weights Source: {model_file})")
        
        # Load specific test data for this variant
        X_test_v, _ = get_dataset(test_csv, mode=mode, preprocessing=prep)
        
        # Load model
        m_path = os.path.join(models_dir, model_file)
        model = tf.keras.models.load_model(m_path)
        
        # 3a. Prediction Phase
        # CPU prioritised for batch prediction to ensure stable VRAM management across 
        # heterogeneous architectures and prevent CUDA context overhead between variant swaps
        with tf.device('/CPU:0'):
            y_prob = model.predict(X_test_v, batch_size=32, verbose=0).ravel()
            preds[label] = y_prob
            y_pred = (y_prob > 0.5).astype(int)
        
        # 3b. Binary Metrics
        p_curve, r_curve, _ = precision_recall_curve(y_true, y_prob)
        metrics_summary.append({
            'Variant': label,
            'Accuracy': accuracy_score(y_true, y_pred),
            'Precision': precision_score(y_true, y_pred, zero_division=0),
            'Recall': recall_score(y_true, y_pred, zero_division=0),
            'F1': f1_score(y_true, y_pred, zero_division=0),
            'PR-AUC': auc(r_curve, p_curve),
            'Params': model.count_params(),
            'Size (MB)': get_size_mb(m_path)
        })
        
        # 3c. Latency
        in_shape = (1, 24, 40, 1) if 'Native' in label else (1, 224, 224, X_test_v.shape[-1])
        dummy_in = np.random.rand(*in_shape).astype(np.float32)
        metrics_summary[-1]['Latency (ms)'] = measure_latency(lambda x, m=model: m(x, training=False), dummy_in)

        # 3d. Sub-class Sensitivity (Recall per sub-class)
        sub_metrics = {}
        for sc in all_subclasses:
            mask = df_test['sub_class'] == sc
            if mask.any() and sc != 'No-Anomaly':
                # Recall for this specific anomaly type
                sc_recall = recall_score(y_true[mask], y_pred[mask], zero_division=0)
                sub_metrics[f'Recall_{sc}'] = sc_recall
        metrics_summary[-1].update(sub_metrics)

        # Clean-up
        del model, X_test_v
        tf.keras.backend.clear_session()

    # -----------------------------------------------------------------------
    # 4. Detailed Terminal Reporting
    # -----------------------------------------------------------------------
    df_results = pd.DataFrame(metrics_summary)
    
    print("\n" + "!"*80)
    print("FINAL CONSOLIDATED PROJECT METRICS")
    print("!"*80)

    for label in [v[0] for v in VARIANTS_CONFIG]:
        y_prob = preds[label]
        y_pred = (y_prob > 0.5).astype(int)
        
        print(f"\n>>> DETAILED ANALYSIS: {label}")
        print("-" * len(f">>> DETAILED ANALYSIS: {label}"))
        print("\n[Binary Confusion Matrix]")
        cm = confusion_matrix(y_true, y_pred)
        print(f"            Predicted Neg    Predicted Pos")
        print(f"Actual Neg: {cm[0,0]:<15} {cm[0,1]:<15}")
        print(f"Actual Pos: {cm[1,0]:<15} {cm[1,1]:<15}")

        print("\n[Sub-Class Performance (Recall per Anomaly Type)]")
        # Find which anomalies were missed (False Negatives)
        for sc in all_subclasses:
            if sc == 'No-Anomaly': continue
            mask = df_test['sub_class'] == sc
            if mask.any():
                sc_total = mask.sum()
                sc_found = ((y_pred == 1) & mask).sum()
                sc_recall = sc_found / sc_total
                print(f"  {sc:<20}: {sc_recall:.1%} ({sc_found}/{sc_total})")

    # Final Summary Table Sort by PR-AUC
    print("\n\n" + "="*100)
    print("GLOBAL LEADERBOARD (Sorted by PR-AUC)")
    print("="*100)
    cols = ['Variant', 'PR-AUC', 'F1', 'Recall', 'Latency (ms)', 'Size (MB)']
    print(df_results[cols].sort_values(by='PR-AUC', ascending=False).to_string(index=False))
    print("="*100)

    # -----------------------------------------------------------------------
    # 3.5 Error Analysis (TP/TN/FP/FN grids)
    # -----------------------------------------------------------------------
    print("\nGenerating error analysis grids (TP/TN/FP/FN) …")
    
    # Load metadata for sub-class labels
    try:
        with open(os.path.join(base_dir, 'module_metadata.json'), 'r') as f:
            import json
            meta = json.load(f)
    except:
        meta = {}

    def _generate_error_grid(label, preds_prob, filename):
        y_pred = (preds_prob > 0.5).astype(int)
        
        tp_idx = np.where((y_true == 1) & (y_pred == 1))[0]
        tn_idx = np.where((y_true == 0) & (y_pred == 0))[0]
        fp_idx = np.where((y_true == 0) & (y_pred == 1))[0]
        fn_idx = np.where((y_true == 1) & (y_pred == 0))[0]
        
        # 4 categories x 16 samples = 64 images total
        samples_per_cat = 16
        fig, axes = plt.subplots(4, samples_per_cat, figsize=(28, 12))
        categories = [
            ('True Positives', tp_idx, '#2ecc71'), 
            ('True Negatives', tn_idx, '#273c75'), 
            ('False Positives', fp_idx, '#e67e22'), 
            ('False Negatives', fn_idx, '#e84118')
        ]
        
        for row, (cat_name, indices, color) in enumerate(categories):
            # Centered label for the row
            axes[row, 0].text(-0.6, 0.5, cat_name, va='center', ha='right', 
                             fontsize=14, fontweight='bold', color=color, 
                             transform=axes[row,0].transAxes)
            
            selected = np.random.choice(indices, min(len(indices), samples_per_cat), replace=False)
            
            for col, idx in enumerate(selected):
                ax = axes[row, col]
                img_rel = df_test.iloc[idx]['image_filepath']
                img_p = os.path.join(project_root, img_rel)
                img = cv2.imread(img_p, cv2.IMREAD_GRAYSCALE)
                
                # Fetch sub-class from meta
                # Match path logic from dataset_prep: keys are image IDs (basename without extension)
                img_key = os.path.splitext(os.path.basename(img_rel))[0]
                sub_class = meta.get(img_key, meta.get(img_rel, {})).get('anomaly_class', 'unknown')
                
                ax.imshow(img, cmap='gray')
                # Probability and sub-class label
                ax.set_title(f"P:{preds_prob[idx]:.2f}\n{sub_class}", fontsize=8, pad=2)
                ax.axis('off')
                
            # Hide empty axes
            for col in range(len(selected), samples_per_cat):
                axes[row, col].axis('off')

        plt.suptitle(f'Visual Confusion Matrix: {label}\n(Top: Correct | Bottom: Errors)', fontsize=18, y=0.98)
        plt.tight_layout(rect=[0.05, 0.03, 1, 0.95])
        plt.savefig(os.path.join(out_dir, filename), dpi=300)
        plt.close()

    # Only run error analysis for the main variants and truncated variants
    for label in [v[0] for v in VARIANTS_CONFIG]:
        safe_name = label.replace('|', '_').replace(' ', '').lower()
        _generate_error_grid(label, preds[label], f'error_analysis_{safe_name}.png')

    # -----------------------------------------------------------------------
    # 4. PR Curves
    # -----------------------------------------------------------------------
    print("\nPlotting PR curves …")
    fig, ax = plt.subplots(figsize=(10, 7))

    for label, _, _, _, colour, ls in VARIANTS_CONFIG:
        p, r, _ = precision_recall_curve(y_true, preds[label])
        auc_val = auc(r, p)
        ax.plot(r, p, lw=2.5, color=colour, linestyle=ls,
                label=f'{label}  (AUC={auc_val:.3f})')

    ax.set_xlabel('Recall',    fontsize=13)
    ax.set_ylabel('Precision', fontsize=13)
    ax.set_title('Precision–Recall Curves: Preprocessing Method Comparison',
                 fontsize=15)
    ax.legend(fontsize=11, framealpha=0.9)
    ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    pr_path = os.path.join(out_dir, 'pr_curves_comparison.png')
    plt.savefig(pr_path, dpi=300)
    plt.close()
    print(f"  Saved → {pr_path}")

    # -----------------------------------------------------------------------
    # 5. Latency & size charts
    # -----------------------------------------------------------------------
    # Shorten labels for chart
    labels_short = [
        'Micro\nNative', 'Micro\nPad', 'Micro\nInt',
        'MobBase\nPad', 'MobBase\nInt',
        'MobTr\nPad', 'MobTr\nInt',
        'RNBase\nPad', 'RNBase\nInt',
        'RNTr\nPad', 'RNTr\nInt',
    ]
    colours = [v[4] for v in VARIANTS_CONFIG]
    lat_vals  = [r['Latency (ms)'] for r in metrics_summary]
    size_vals = [r['Size (MB)'] for r in metrics_summary]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    x = np.arange(len(labels_short))
    bars1 = ax1.bar(x, lat_vals, color=colours, edgecolor='black', linewidth=0.6, width=0.55)
    ax1.set_xticks(x); ax1.set_xticklabels(labels_short, fontsize=11)
    ax1.set_ylabel('Avg Latency (ms)', fontsize=12)
    ax1.set_title('Inference Latency', fontsize=13)
    ax1.bar_label(bars1, fmt='%.2f ms', padding=4, fontsize=9)
    ax1.set_ylim(0, max(lat_vals) * 1.25)

    bars2 = ax2.bar(x, size_vals, color=colours, edgecolor='black', linewidth=0.6, width=0.55)
    ax2.set_xticks(x); ax2.set_xticklabels(labels_short, fontsize=11)
    ax2.set_ylabel('Model Size (MB)', fontsize=12)
    ax2.set_title('Model Size on Disk', fontsize=13)
    ax2.bar_label(bars2, fmt='%.1f MB', padding=4, fontsize=9)
    ax2.set_ylim(0, max(size_vals) * 1.25)

    plt.suptitle('Latency & Size: Preprocessing Method Comparison',
                 fontsize=14, y=1.01)
    plt.tight_layout()
    lat_path = os.path.join(out_dir, 'latency_comparison.png')
    plt.savefig(lat_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {lat_path}")

    # -----------------------------------------------------------------------
    # 6. Summary table
    # -----------------------------------------------------------------------
    csv_path = os.path.join(out_dir, 'summary_table.csv')
    df_results.to_csv(csv_path, index=False)
    print(f"\n  Full CSV Saved → {csv_path}")

    # -----------------------------------------------------------------------
    # 7. Grad-CAM comparison grids
    # -----------------------------------------------------------------------
    print("\nGenerating Grad-CAM comparison grids …")
    
    # Specific images for report cohesion
    report_images = [
        'images/0.jpg',      # offline-module
        'images/6.jpg',      # offline-module
        'images/8798.jpg',   # vegetation
        'images/6975.jpg',   # cracking
        'images/19693.jpg'   # non-anomalous
    ]

    def _generate_comparison(model_file_a, model_file_b, load_a, load_b, title_a, title_b, filename):
        """Sequential loading for Grad-CAM to keep memory low."""
        m_a = tf.keras.models.load_model(os.path.join(models_dir, model_file_a))
        m_b = tf.keras.models.load_model(os.path.join(models_dir, model_file_b))

        n_samples = len(report_images)
        fig = plt.figure(figsize=(16, 2.5 * n_samples))
        gs = gridspec.GridSpec(n_samples, 3, figure=fig, hspace=0.15, wspace=0.06,
                               left=0.04, right=0.96, top=0.93, bottom=0.04)

        for col, title in enumerate(['Original', title_a, title_b]):
            ax = fig.add_subplot(gs[0, col])
            ax.set_title(title, fontsize=12, pad=10, fontweight='bold')
            ax.axis('off')

        for row_i, rel_path in enumerate(report_images):
            abs_p = os.path.join(project_root, rel_path)
            if not os.path.exists(abs_p):
                print(f"    Warning: Image not found {rel_path}")
                continue
                
            orig_gray = cv2.imread(abs_p, cv2.IMREAD_GRAYSCALE)
            if orig_gray is None: continue
            orig_bgr  = cv2.resize(cv2.cvtColor(orig_gray, cv2.COLOR_GRAY2BGR), (224, 224))

            tensor_a, _ = load_a(abs_p, 1)
            arr_a = np.expand_dims(tensor_a.numpy(), axis=0)
            tensor_b, _ = load_b(abs_p, 1)
            arr_b = np.expand_dims(tensor_b.numpy(), axis=0)

            hm_a = gradcam_heatmap(m_a, arr_a)
            hm_b = gradcam_heatmap(m_b, arr_b)

            base_a = np.uint8(arr_a[0, :, :, ::-1] * 255) if arr_a.shape[-1] == 3 else np.uint8(cv2.cvtColor(np.uint8(arr_a[0, :, :, 0] * 255), cv2.COLOR_GRAY2BGR))
            base_b = np.uint8(arr_b[0, :, :, ::-1] * 255) if arr_b.shape[-1] == 3 else np.uint8(cv2.cvtColor(np.uint8(arr_b[0, :, :, 0] * 255), cv2.COLOR_GRAY2BGR))

            for col_i, img_bgr in enumerate([orig_bgr, overlay_gradcam(base_a, hm_a), overlay_gradcam(base_b, hm_b)]):
                ax = fig.add_subplot(gs[row_i, col_i])
                ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
                ax.set_xticks([]); ax.set_yticks([])
                if col_i == 0:
                    fname = os.path.basename(rel_path)
                    ax.set_ylabel(f'{fname}', fontsize=10, labelpad=6)

        fig.suptitle(f'Grad-CAM Saliency: {title_a} vs {title_b}', fontsize=14, y=0.98)
        path = os.path.join(out_dir, filename)
        plt.savefig(path, dpi=300)
        plt.close(fig)
        
        del m_a, m_b
        tf.keras.backend.clear_session()
        print(f"  Saved → {path}")

    def _generate_model_report(model_file, load_fn, label, filename_prefix):
        """Generate Grad-CAM and Feature Maps for the 5 report images for a single model."""
        m = tf.keras.models.load_model(os.path.join(models_dir, model_file))
        
        # 1. Grad-CAM Grid (5 images)
        fig_gc, axes_gc = plt.subplots(len(report_images), 2, figsize=(8, 3 * len(report_images)))
        
        # 2. Feature Maps Grid (5 images x 4 filters)
        # Find first conv layer
        first_conv = None
        for layer in m.layers:
            if isinstance(layer, tf.keras.layers.Conv2D):
                first_conv = layer
                break
        
        if first_conv is not None:
            feature_model = tf.keras.models.Model(inputs=m.inputs, outputs=first_conv.output)
            # 5 images (rows) x 16 filters (cols)
            fig_fm, axes_fm = plt.subplots(len(report_images), 16, figsize=(24, 2 * len(report_images)))

        for i, rel_path in enumerate(report_images):
            abs_p = os.path.join(project_root, rel_path)
            if not os.path.exists(abs_p): continue
            
            # Load and heatmap
            tensor, _ = load_fn(abs_p, 1)
            arr = np.expand_dims(tensor.numpy(), axis=0)
            hm = gradcam_heatmap(m, arr)
            
            # Base image for overlay
            base = np.uint8(arr[0, :, :, ::-1] * 255) if arr.shape[-1] == 3 else \
                   np.uint8(cv2.cvtColor(np.uint8(arr[0, :, :, 0] * 255), cv2.COLOR_GRAY2BGR))
            overlay = overlay_gradcam(base, hm)
            
            # Plot Grad-CAM
            axes_gc[i, 0].imshow(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
            axes_gc[i, 0].set_title(f"Orig: {os.path.basename(rel_path)}", fontsize=9)
            axes_gc[i, 0].axis('off')
            axes_gc[i, 1].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
            axes_gc[i, 1].set_title("Grad-CAM Overlay", fontsize=9)
            axes_gc[i, 1].axis('off')
            
            # Plot Feature Maps (First 16 filters)
            if first_conv is not None:
                features = feature_model.predict(arr, verbose=0)[0]
                n_filters = min(features.shape[-1], 16)
                for f_idx in range(16):
                    ax_f = axes_fm[i, f_idx]
                    if f_idx < n_filters:
                        ax_f.imshow(features[:, :, f_idx], cmap='viridis')
                    if i == 0: ax_f.set_title(f"F{f_idx+1}", fontsize=10)
                    if f_idx == 0: ax_f.set_ylabel(os.path.basename(rel_path), fontsize=9)
                    ax_f.set_xticks([]); ax_f.set_yticks([])

        fig_gc.suptitle(f'Grad-CAM Analysis: {label}', fontsize=14)
        fig_gc.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.figure(fig_gc.number)
        plt.savefig(os.path.join(out_dir, f'report_gradcam_{filename_prefix}.png'), dpi=300)
        plt.close(fig_gc)

        if first_conv is not None:
            fig_fm.suptitle(f'First Conv Layer Feature Maps: {label}', fontsize=14)
            fig_fm.tight_layout(rect=[0, 0.03, 1, 0.95])
            plt.figure(fig_fm.number)
            plt.savefig(os.path.join(out_dir, f'report_features_{filename_prefix}.png'), dpi=300)
            plt.close(fig_fm)

        del m
        tf.keras.backend.clear_session()
        print(f"  Saved report visuals for {label}")

    _generate_comparison(
        'resnet50_base_padded.h5', 'resnet50_base_interp.h5',
        load_resnet_image, load_interpolated_resnet_image,
        'ResNet50  |  Padding', 'ResNet50  |  Interpolation',
        'gradcam_resnet_comparison.png'
    )

    _generate_comparison(
        'mobilenetv2_padded.h5', 'mobilenetv2_interp.h5',
        load_resnet_image, load_interpolated_resnet_image,
        'MobileNetV2  |  Padding', 'MobileNetV2  |  Interpolation',
        'gradcam_mobilenet_comparison.png'
    )

    # Comparison for Micro-CNN variants
    _generate_comparison(
        'micro_cnn_native.h5', 'micro_cnn_padded.h5',
        load_micro_image, load_padded_micro_image,
        'Micro-CNN  |  Native', 'Micro-CNN  |  Padding',
        'gradcam_micro_native_vs_padded.png'
    )

    _generate_comparison(
        'micro_cnn_padded.h5', 'micro_cnn_interp.h5',
        load_padded_micro_image, load_interpolated_micro_image,
        'Micro-CNN  |  Padding', 'Micro-CNN  |  Interpolation',
        'gradcam_micro_padded_vs_interp.png'
    )

    # Individual Model Report Visuals
    # -----------------------------------------------------------------------
    print("\nGenerating individual model report visuals (Grad-CAM & Features) …")
    for label, model_file, mode, prep, _, _ in VARIANTS_CONFIG:
        # Resolve loader
        if 'Native' in label: lfn = load_micro_image
        elif 'Padding' in label: lfn = load_padded_micro_image if 'Micro' in label else load_resnet_image
        else: lfn = load_interpolated_micro_image if 'Micro' in label else load_interpolated_resnet_image
        
        safe_name = label.replace('|', '_').replace(' ', '').lower()
        _generate_model_report(model_file, lfn, label, safe_name)
    
    # -----------------------------------------------------------------------
    # 9. Truncated vs Base Comparisons
    # -----------------------------------------------------------------------
    print("\nGenerating Truncated vs Base comparison grids …")
    
    # ResNet Padding
    _generate_comparison(
        'resnet50_base_padded.h5', 'truncated_resnet_padded.h5',
        load_resnet_image, load_resnet_image,
        'ResNet50 Base | Pad', 'ResNet50 Trunc | Pad',
        'comp_resnet_base_vs_trunc_padded.png'
    )
    
    # ResNet Interp
    _generate_comparison(
        'resnet50_base_interp.h5', 'truncated_resnet_interp.h5',
        load_interpolated_resnet_image, load_interpolated_resnet_image,
        'ResNet50 Base | Interp', 'ResNet50 Trunc | Interp',
        'comp_resnet_base_vs_trunc_interp.png'
    )
    
    # MobileNet Padding
    _generate_comparison(
        'mobilenetv2_padded.h5', 'mobilenetv2_trunc_padded.h5',
        load_resnet_image, load_resnet_image,
        'MobNet Base | Pad', 'MobNet Trunc | Pad',
        'comp_mobnet_base_vs_trunc_padded.png'
    )
    
    # MobileNet Interp
    _generate_comparison(
        'mobilenetv2_interp.h5', 'mobilenetv2_trunc_interp.h5',
        load_interpolated_resnet_image, load_interpolated_resnet_image,
        'MobNet Base | Interp', 'MobNet Trunc | Interp',
        'comp_mobnet_base_vs_trunc_interp.png'
    )

    print("\n✓ Preprocessing comparison evaluation complete.")
    print(f"  All outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()

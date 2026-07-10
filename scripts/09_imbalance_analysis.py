import os
import cv2
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import recall_score, precision_score, accuracy_score, precision_recall_curve, auc
from tensorflow.keras.models import load_model, Model
import tensorflow as tf
import traceback

physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    try:
        for gpu in physical_devices:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(f"GPU Error: {e}")

def gradcam_heatmap(model, img_array, last_conv_name=None):
    """
    Computes spatial saliency maps via Gradient-weighted Class Activation Mapping.
    Isolates the final convolutional layer to identify feature activations prioritised 
    by the classifier during anomaly detection.
    """
    if last_conv_name is None:
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_name = layer.name
                break
                
    grad_model = Model(inputs=model.inputs, outputs=[model.get_layer(last_conv_name).output, model.output])
    img_tensor = tf.cast(img_array, tf.float32)
    
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor)
        # Loss associated with the positive (anomaly) class index
        loss = predictions[:, 0]
        
    grads = tape.gradient(loss, conv_outputs)
    # Global Average Pooling of gradients to quantify importance of each feature map
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Weighted linear combination of feature maps
    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    # ReLU prioritised to suppress pixels that negatively impact the target class probability
    heatmap = tf.nn.relu(heatmap)
    
    # Normalisation to [0, 1] range for jet-map overlay consistency
    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
        
    return heatmap.numpy()

def overlay_gradcam(orig_bgr, heatmap, alpha=0.45):
    h, w = orig_bgr.shape[:2]
    heat_u8 = np.uint8(255 * heatmap)
    heat_resized = cv2.resize(heat_u8, (w, h))
    coloured = cv2.applyColorMap(heat_resized, cv2.COLORMAP_JET)
    return cv2.addWeighted(orig_bgr, 1 - alpha, coloured, alpha, 0)

def train_imbalance_variant(model_path, train_csv, val_csv, variant='weighted'):
    if os.path.exists(model_path): 
        print(f"Model {model_path} already exists. Skipping training.")
        return
    print(f"Training {variant} variant -> {model_path}")
    from dataset_utils import get_balanced_dataset_from_df
    df_train = pd.read_csv(train_csv)
    df_val = pd.read_csv(val_csv)
    df_cv = pd.concat([df_train, df_val], ignore_index=True)
    
    ds_train, num_h = get_balanced_dataset_from_df(df_cv, train_csv, batch_size=32, mode='micro', preprocessing='padding_224')
    steps = (num_h * 2) // 32
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_models", os.path.join(base_dir, "03_train_models.py"))
    train_models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_models)
    
    model = train_models.build_micro_cnn_large()
    
    if variant == 'weighted':
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        model.fit(ds_train, epochs=5, steps_per_epoch=steps, class_weight={0: 1.0, 1: 3.0})
    elif variant == 'focal':
        import tensorflow.keras.backend as K
        def focal_loss(gamma=2.0, alpha=0.75):
            def focal_loss_fixed(y_true, y_pred):
                y_true = tf.cast(y_true, tf.float32)
                alpha_t = y_true*alpha + (K.ones_like(y_true)-y_true)*(1-alpha)
                p_t = y_true*y_pred + (K.ones_like(y_true)-y_true)*(1-y_pred) + K.epsilon()
                return - K.mean(alpha_t * K.pow((K.ones_like(y_true)-p_t), gamma) * K.log(p_t))
            return focal_loss_fixed
        model.compile(optimizer='adam', loss=focal_loss(gamma=2.0, alpha=0.75), metrics=['accuracy'])
        model.fit(ds_train, epochs=5, steps_per_epoch=steps)
    
    model.save(model_path)

def generate_visual_confusion_matrix(y_true, y_pred, y_prob, df_combined, label, out_dir, project_root):
    safe_name = label.replace(" ", "_").replace("+", "plus").lower()
    
    tp_idx = df_combined.index[(y_true == 1) & (y_pred == 1)].tolist()
    tn_idx = df_combined.index[(y_true == 0) & (y_pred == 0)].tolist()
    fp_idx = df_combined.index[(y_true == 0) & (y_pred == 1)].tolist()
    fn_idx = df_combined.index[(y_true == 1) & (y_pred == 0)].tolist()
    
    samples_per_cat = 16
    fig, axes = plt.subplots(4, samples_per_cat, figsize=(28, 12))
    categories = [
        ('True Positives', tp_idx, '#2ecc71'), 
        ('True Negatives', tn_idx, '#273c75'), 
        ('False Positives', fp_idx, '#e67e22'), 
        ('False Negatives', fn_idx, '#e84118')
    ]
    
    for row, (cat_name, indices, color) in enumerate(categories):
        axes[row, 0].text(-0.6, 0.5, cat_name, va='center', ha='right', 
                         fontsize=14, fontweight='bold', color=color, 
                         transform=axes[row,0].transAxes)
        
        selected = np.random.choice(indices, min(len(indices), samples_per_cat), replace=False) if len(indices) > 0 else []
        
        for col, idx in enumerate(selected):
            row_data = df_combined.iloc[idx]
            img_path = os.path.join(project_root, row_data['image_filepath'])
            if os.path.exists(img_path):
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                axes[row, col].imshow(img, cmap='gray')
                prob = row_data['prob']
                sc = row_data['anomaly_class'] if pd.notna(row_data['anomaly_class']) else 'Healthy'
                axes[row, col].set_title(f'P:{prob:.2f}\n{sc}', fontsize=9.5)
            axes[row, col].axis('off')
            
        for col in range(len(selected), samples_per_cat):
            axes[row, col].axis('off')

    plt.suptitle(f'Visual Confusion Matrix: {label}\n(Top: Correct | Bottom: Errors)', fontsize=18, y=0.98)
    plt.tight_layout(rect=[0.05, 0.03, 1, 0.95])
    plt.savefig(os.path.join(out_dir, f'vcm_{safe_name}.png'), dpi=300)
    plt.close()

def generate_report_visuals(model, label, out_dir, project_root, prefix_rewrite=None):
    from dataset_utils import load_padded_micro_image
    safe_name = label.replace(" ", "_").replace("+", "plus").lower()
    
    report_images = [
        'images/0.jpg',
        'images/6.jpg',
        'images/8798.jpg',
        'images/6975.jpg',
        'images/19693.jpg'
    ]
    
    first_conv = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Conv2D):
            first_conv = layer
            break
            
    fig_gc, axes_gc = plt.subplots(len(report_images), 2, figsize=(8, 3 * len(report_images)))
    if first_conv is not None:
        feature_model = Model(inputs=model.inputs, outputs=first_conv.output)
        fig_fm, axes_fm = plt.subplots(len(report_images), 16, figsize=(24, 2 * len(report_images)))
        
    for i, rel_path in enumerate(report_images):
        if prefix_rewrite:
            rel_path = rel_path.replace('images/', prefix_rewrite)
        abs_p = os.path.join(project_root, rel_path)
        
        if not os.path.exists(abs_p):
            continue
            
        tensor, _ = load_padded_micro_image(abs_p, 1)
        arr = np.expand_dims(tensor.numpy(), axis=0)
        
        orig_gray = cv2.imread(abs_p, cv2.IMREAD_GRAYSCALE)
        orig_bgr = cv2.resize(cv2.cvtColor(orig_gray, cv2.COLOR_GRAY2BGR), (224, 224))
        
        hm = gradcam_heatmap(model, arr)
        base_img = cv2.cvtColor(np.uint8(arr[0, :, :, 0] * 255), cv2.COLOR_GRAY2BGR)
        overlay = overlay_gradcam(base_img, hm)
        
        axes_gc[i, 0].imshow(orig_bgr)
        axes_gc[i, 0].set_title(f'Orig: {os.path.basename(rel_path)}')
        axes_gc[i, 0].axis('off')
        
        axes_gc[i, 1].imshow(overlay)
        axes_gc[i, 1].set_title('Grad-CAM Overlay')
        axes_gc[i, 1].axis('off')
        
        if first_conv is not None:
            fmaps = feature_model.predict(arr, verbose=0)
            ax_fm_row = axes_fm[i] if len(report_images) > 1 else axes_fm
            for f_idx in range(min(16, fmaps.shape[-1])):
                ax_fm_row[f_idx].imshow(fmaps[0, :, :, f_idx], cmap='viridis')
                ax_fm_row[f_idx].axis('off')
                if i == 0:
                    ax_fm_row[f_idx].set_title(f'F{f_idx+1}')

    fig_gc.suptitle(f'Grad-CAM Analysis: {label}', fontsize=14)
    fig_gc.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig_gc.savefig(os.path.join(out_dir, f'gradcam_{safe_name}.png'), dpi=300)
    plt.close(fig_gc)
    
    if first_conv is not None:
        fig_fm.suptitle(f'First Conv Feature Maps: {label}', fontsize=16)
        fig_fm.tight_layout(rect=[0, 0.03, 1, 0.95])
        fig_fm.savefig(os.path.join(out_dir, f'feature_maps_{safe_name}.png'), dpi=300)
        plt.close(fig_fm)

def evaluate_variant(model_path, test_csv, metadata_json, label, out_dir, project_root, prefix_rewrite=None):
    print(f"Evaluating {label}")
    df_test = pd.read_csv(test_csv)
    df_meta = pd.read_json(metadata_json).transpose()
    df_test['image_id'] = df_test['image_filepath'].apply(lambda x: os.path.basename(x).split('.')[0])
    df_meta['image_id'] = df_meta.index.astype(str)
    df_test['image_id'] = df_test['image_id'].astype(str)
    if 'anomaly_class' in df_test.columns:
        df_test = df_test.drop(columns=['anomaly_class'])
        
    df_combined = pd.merge(df_test, df_meta[['image_id', 'anomaly_class']], on='image_id', how='left')
    
    test_csv_to_use = test_csv
    if prefix_rewrite:
        df_test['image_filepath'] = df_test['image_filepath'].str.replace('images/', prefix_rewrite, regex=False)
        temp_csv = test_csv.replace('test.csv', f"test_temp_{np.random.randint(10000)}.csv")
        df_test.to_csv(temp_csv, index=False)
        test_csv_to_use = temp_csv

    from dataset_utils import get_dataset
    test_ds, _ = get_dataset(test_csv_to_use, batch_size=32, shuffle=False, mode='micro', preprocessing='padding_224')
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_models", os.path.join(base_dir, "03_train_models.py"))
    train_models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_models)

    if 'micro_cnn_padded' in model_path:
        model = train_models.build_micro_cnn_large()
    else:
        model = tf.keras.models.load_model(model_path, compile=False)
        
    model.load_weights(model_path)
    preds_proba = model.predict(test_ds).flatten()
    preds = (preds_proba > 0.5).astype(int)
    
    df_combined['prob'] = preds_proba
    df_combined['pred'] = preds
    
    if prefix_rewrite and os.path.exists(test_csv_to_use):
        os.remove(test_csv_to_use)
        
    generate_visual_confusion_matrix(df_combined['label'].values, preds, preds_proba, df_combined, label, out_dir, project_root)
    generate_report_visuals(model, label, out_dir, project_root, prefix_rewrite)
    tf.keras.backend.clear_session()
    
    subclasses = df_combined[df_combined['label'] == 1]['anomaly_class'].dropna().unique()
    healthy_df = df_combined[df_combined['label'] == 0]
    
    results = []
    
    for sc in subclasses:
        sc_df = df_combined[df_combined['anomaly_class'] == sc]
        subset = pd.concat([healthy_df, sc_df])
        if len(subset) > 0:
            y_t = subset['label']
            y_p = subset['pred']
            y_prob = subset['prob']
            
            p, r, _ = precision_recall_curve(y_t, y_prob)
            pr_auc = auc(r, p)
            results.append({
                'Variant': label,
                'Subclass': sc,
                'Count': len(sc_df),
                'Recall': recall_score(y_t, y_p, zero_division=0),
                'Precision': precision_score(y_t, y_p, zero_division=0),
                'Accuracy': accuracy_score(y_t, y_p),
                'PR-AUC': pr_auc
            })
            
    results.append({
        'Variant': label,
        'Subclass': 'Healthy',
        'Count': len(healthy_df),
        'Recall': (healthy_df['pred'] == 0).mean(),
        'Precision': np.nan, 
        'Accuracy': np.nan,
        'PR-AUC': np.nan
    })

    return pd.DataFrame(results)

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = base_dir
    train_csv = os.path.join(base_dir, 'data_splits', 'train.csv')
    val_csv = os.path.join(base_dir, 'data_splits', 'val.csv')
    test_csv = os.path.join(base_dir, 'data_splits', 'test.csv')
    metadata_json = os.path.join(base_dir, 'module_metadata.json')
    models_dir = os.path.join(base_dir, 'models')
    
    out_dir = os.path.join(base_dir, 'outputs', 'imbalance_analysis_v2')
    os.makedirs(out_dir, exist_ok=True)
    
    baseline_path = os.path.join(models_dir, 'micro_cnn_padded.h5')
    weighted_path = os.path.join(models_dir, 'micro_cnn_padded_weighted.h5')
    focal_path = os.path.join(models_dir, 'micro_cnn_padded_focal.h5')
    
    try:
        train_imbalance_variant(weighted_path, train_csv, val_csv, variant='weighted')
        train_imbalance_variant(focal_path, train_csv, val_csv, variant='focal')
    except Exception as e:
        print("Training failed or skipped: ", e)
        traceback.print_exc()

    configs = [
        ('Baseline Padded', baseline_path, None),
        ('Weighted Loss', weighted_path, None),
        ('Focal Loss', focal_path, None),
        ('Baseline + CLAHE', baseline_path, 'images_preprocessed/clahe/'),
        ('Baseline + Gamma 2.0', baseline_path, 'images_preprocessed/gamma_2.0/'),
        ('Baseline + Laplacian', baseline_path, 'images_preprocessed/laplacian/')
    ]

    all_res = []
    for label, path, rewrite in configs:
        if os.path.exists(path):
            df_res = evaluate_variant(path, test_csv, metadata_json, label, out_dir, project_root, rewrite)
            all_res.append(df_res)
            
    final_df = pd.concat(all_res, ignore_index=True)
    csv_path = os.path.join(out_dir, 'detailed_metrics.csv')
    final_df.to_csv(csv_path, index=False)
    
    print("\n--- Detailed Subclass Metrics ---")
    print(final_df.to_string())
    print(f"\nAnalysis complete. Visuals at {out_dir}")

if __name__ == '__main__':
    main()

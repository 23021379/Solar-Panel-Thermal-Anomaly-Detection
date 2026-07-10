import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import precision_recall_curve, auc, recall_score
import joblib
import cv2

# GPU Memory Management
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    for gpu in physical_devices:
        tf.config.experimental.set_memory_growth(gpu, True)
    

import lightgbm as lgb
from dataset_utils import get_dataset, load_micro_image, load_resnet_image
from scipy.spatial.distance import cdist

# For Grad-CAM
from tf_keras_vis.gradcam import Gradcam
from tf_keras_vis.utils.model_modifiers import ReplaceToLinear
from tf_keras_vis.utils.scores import CategoricalScore

def get_model_size_mb(model_path):
    return os.path.getsize(model_path) / (1024 * 1024)

def measure_latency(model, sample_input, model_type='keras', num_passes=500):
    """
    Quantifies inference latency to validate suitability for real-time edge deployment.
    500 passes utilised to achieve a statistically significant mean
    """
    if model_type == 'keras':
        _ = model.predict(sample_input, verbose=0) # Warm-up pass to initialise graph/kernels
    
    start_time = time.perf_counter()
    for _ in range(num_passes):
        if model_type == 'keras':
            model.predict(sample_input, verbose=0)
        elif model_type == 'kmeans':
            # Direct distance calculation used for K-Means to reflect actual runtime logic
            _ = np.argmin(cdist(sample_input, model.cluster_centers_), axis=1)
        else:
            _ = model.predict(sample_input)
    end_time = time.perf_counter()
    return ((end_time - start_time) / num_passes) * 1000.0

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, 'models')
    outputs_dir = os.path.join(base_dir, 'outputs')
    os.makedirs(outputs_dir, exist_ok=True)
    
    test_csv = os.path.join(base_dir, 'data_splits', 'test.csv')
    df_test = pd.read_csv(test_csv)
    y_true = df_test['label'].values
    
    print(f"Ingesting evaluation datasets from {test_csv}")
    test_X_micro_native, _ = get_dataset(test_csv, batch_size=32, shuffle=False, mode='micro', preprocessing='padding')
    test_X_resnet, _ = get_dataset(test_csv, batch_size=32, shuffle=False, mode='resnet')
    
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(test_csv)))
    spatial_features = []
    for p_path in df_test['image_filepath']:
        abs_p = os.path.join(project_root, p_path)
        img = cv2.imread(abs_p, cv2.IMREAD_GRAYSCALE)
        # Downsampling to 24x40 to maintain consistency with the tabular baseline's input vector
        img = cv2.resize(img, (40, 24)).flatten() / 255.0
        spatial_features.append(img)
    X_test_flat = np.array(spatial_features, dtype=np.float64)
    
    print("Initialising model architectures and restoring optimised weights")
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_models", os.path.join(base_dir, "03_train_models.py"))
    train_models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_models)

    micro_cnn_native = train_models.build_micro_cnn_native()
    micro_cnn_native.load_weights(os.path.join(models_dir, 'micro_cnn_native.h5'))
    
    micro_cnn_padded = train_models.build_micro_cnn_large()
    micro_cnn_padded.load_weights(os.path.join(models_dir, 'micro_cnn_padded.h5'))
    
    trunc_resnet = train_models.build_truncated_resnet(pooling='max')
    trunc_resnet.load_weights(os.path.join(models_dir, 'truncated_resnet_padded.h5'))

    resnet50_base = train_models.build_resnet50_base(pooling='avg')
    resnet50_base.load_weights(os.path.join(models_dir, 'resnet50_base_padded.h5'))

    mobilenetv2 = train_models.build_mobilenetv2(pooling='avg')
    mobilenetv2.load_weights(os.path.join(models_dir, 'mobilenetv2_padded.h5'))
    
    tiny_mlp = train_models.build_tiny_mlp()
    tiny_mlp.load_weights(os.path.join(models_dir, 'tiny_mlp.h5'))
    
    kmeans = joblib.load(os.path.join(models_dir, 'kmeans_model.pkl'))
    svm = joblib.load(os.path.join(models_dir, 'svm_model.pkl'))
    rf = joblib.load(os.path.join(models_dir, 'rf_model.pkl'))
    lgbm = joblib.load(os.path.join(models_dir, 'lgbm_model.pkl'))
    logreg = joblib.load(os.path.join(models_dir, 'logreg_model.pkl'))
    gbc = joblib.load(os.path.join(models_dir, 'gbc_model.pkl'))
    knn = joblib.load(os.path.join(models_dir, 'knn_model.pkl'))
    
    # 1. Precision-Recall Curves
    print("Executing batch inference for Precision-Recall diagnostic curves")
    
    # CPU prioritised for batch inference to prevent VRAM fragmentation 
    # when switching between  ResNet and MobileNet 
    with tf.device('/CPU:0'):
        batch_size = 32
        preds_cnn_native = micro_cnn_native.predict(test_X_micro_native, batch_size=batch_size, verbose=0).ravel()
        preds_rn = trunc_resnet.predict(test_X_resnet, batch_size=batch_size, verbose=0).ravel()
        preds_resnet50 = resnet50_base.predict(test_X_resnet, batch_size=batch_size, verbose=0).ravel()
        preds_mobilenet = mobilenetv2.predict(test_X_resnet, batch_size=batch_size, verbose=0).ravel()
        preds_mlp = tiny_mlp.predict(test_X_micro_native, batch_size=batch_size, verbose=0).ravel()
    
    preds_rf = rf.predict_proba(X_test_flat)[:, 1]
    preds_lgb = lgbm.predict_proba(X_test_flat)[:, 1]
    preds_logreg = logreg.predict_proba(X_test_flat)[:, 1]
    preds_gbc = gbc.predict_proba(X_test_flat)[:, 1]
    preds_knn = knn.predict_proba(X_test_flat)[:, 1]
    
    svm_dec = svm.decision_function(X_test_flat)
    preds_svm = (svm_dec - svm_dec.min()) / (svm_dec.max() - svm_dec.min())
    
    # KMeans logic for PR curve pseudo-probability
    dist_to_clusters = cdist(X_test_flat, kmeans.cluster_centers_)
    preds_kmeans = 1.0 - (dist_to_clusters[:, 1] / (dist_to_clusters.sum(axis=1) + 1e-9))
            
    nn_data = [
        ('Micro-CNN Native', preds_cnn_native, 'red'),
        ('Tiny MLP', preds_mlp, 'cyan'),
        ('ResNet50', preds_resnet50, 'blue'),
        ('MobileNetV2', preds_mobilenet, 'orange')
    ]
    tabular_data = [
        ('LightGBM', preds_lgb, 'green'),
        ('SVM', preds_svm, 'purple'),
        ('Random Forest', preds_rf, 'brown'),
        ('Logistic Reg', preds_logreg, 'magenta'),
        ('Grad Boost', preds_gbc, 'lime'),
        ('KNN', preds_knn, 'pink'),
        ('KMeans', preds_kmeans, 'gray')
    ]
    
    plot_configs = [
        ('pr_curves_nn.png', 'NN Models (Base)', nn_data),
        ('pr_curves_tabular.png', 'Tabular Models', tabular_data),
        ('pr_curves_combined.png', 'All Models', nn_data + [('Trunc ResNet', preds_rn, 'gray')] + tabular_data)
    ]

    for filename, title_suffix, curve_data in plot_configs:
        plt.figure(figsize=(9, 7))
        for name, preds, clr in curve_data:
            p, r, _ = precision_recall_curve(y_true, preds)
            pr_auc = auc(r, p)
            plt.plot(r, p, lw=2, color=clr, label=f'{name} (AUC = {pr_auc:.3f})')
        
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title(f'Precision-Recall Curves ({title_suffix})', fontsize=14)
        plt.legend(loc="lower left", fontsize=11)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.savefig(os.path.join(outputs_dir, filename), dpi=300)
        plt.close()
    
    # Metrics recovery for stats table
    dist_to_clusters_raw = cdist(X_test_flat, kmeans.cluster_centers_)
    preds_kmeans_bins = np.argmin(dist_to_clusters_raw, axis=1)
    recall_kmeans = recall_score(y_true, preds_kmeans_bins)
    recall_cnn_native = recall_score(y_true, preds_cnn_native > 0.2)
    recall_resnet50 = recall_score(y_true, preds_resnet50 > 0.2)
    recall_mobilenet = recall_score(y_true, preds_mobilenet > 0.2)
    recall_rn = recall_score(y_true, preds_rn > 0.2)
    recall_mlp = recall_score(y_true, preds_mlp > 0.2)
    recall_rf = recall_score(y_true, rf.predict(X_test_flat))
    recall_lgb = recall_score(y_true, lgbm.predict(X_test_flat))
    recall_svm = recall_score(y_true, svm.predict(X_test_flat))
    recall_logreg = recall_score(y_true, logreg.predict(X_test_flat))
    recall_gbc = recall_score(y_true, gbc.predict(X_test_flat))
    recall_knn = recall_score(y_true, knn.predict(X_test_flat))
    
    # 2. Inference Latency Benchmarks
    print("\nRunning Latency Benchmark Series (< 5ms target expected for Micro)")
    dummy_img_micro_native = np.random.rand(1, 24, 40, 1).astype(np.float32)
    dummy_img_micro_padded = np.random.rand(1, 224, 224, 1).astype(np.float32)
    dummy_img_resnet = np.random.rand(1, 224, 224, 3).astype(np.float32)
    dummy_img_flat = np.random.rand(1, 24*40).astype(np.float64)
    
    lat_km = measure_latency(kmeans, dummy_img_flat, model_type='kmeans')
    lat_cnn_native = measure_latency(micro_cnn_native, dummy_img_micro_native, model_type='keras')
    lat_cnn_padded = measure_latency(micro_cnn_padded, dummy_img_micro_padded, model_type='keras')
    lat_resnet50 = measure_latency(resnet50_base, dummy_img_resnet, model_type='keras')
    lat_mobilenet = measure_latency(mobilenetv2, dummy_img_resnet, model_type='keras')
    lat_rn = measure_latency(trunc_resnet, dummy_img_resnet, model_type='keras')
    lat_mlp = measure_latency(tiny_mlp, dummy_img_micro_native, model_type='keras')
    lat_svm = measure_latency(svm, dummy_img_flat, model_type='sklearn')
    lat_rf = measure_latency(rf, dummy_img_flat, model_type='sklearn')
    lat_lgb = measure_latency(lgbm, dummy_img_flat, model_type='sklearn')
    lat_logreg = measure_latency(logreg, dummy_img_flat, model_type='sklearn')
    lat_gbc = measure_latency(gbc, dummy_img_flat, model_type='sklearn')
    lat_knn = measure_latency(knn, dummy_img_flat, model_type='sklearn')
    
    sizes_mb = {
        'KMeans': get_model_size_mb(os.path.join(models_dir, 'kmeans_model.pkl')),
        'Micro-CNN Native': get_model_size_mb(os.path.join(models_dir, 'micro_cnn_native.h5')),
        'Micro-CNN Padded': get_model_size_mb(os.path.join(models_dir, 'micro_cnn_padded.h5')),
        'ResNet50': get_model_size_mb(os.path.join(models_dir, 'resnet50_base_padded.h5')),
        'MobileNetV2': get_model_size_mb(os.path.join(models_dir, 'mobilenetv2_padded.h5')),
        'Trunc ResNet': get_model_size_mb(os.path.join(models_dir, 'truncated_resnet_padded.h5')),
        'Tiny MLP': get_model_size_mb(os.path.join(models_dir, 'tiny_mlp.h5')),
        'SVM': get_model_size_mb(os.path.join(models_dir, 'svm_model.pkl')),
        'Random Forest': get_model_size_mb(os.path.join(models_dir, 'rf_model.pkl')),
        'LightGBM': get_model_size_mb(os.path.join(models_dir, 'lgbm_model.pkl')),
        'Logistic Reg': get_model_size_mb(os.path.join(models_dir, 'logreg_model.pkl')),
        'Grad Boost': get_model_size_mb(os.path.join(models_dir, 'gbc_model.pkl')),
        'KNN': get_model_size_mb(os.path.join(models_dir, 'knn_model.pkl'))
    }
    
    stats = [
        ('KMeans', lat_km, recall_kmeans, 0),
        ('LightGBM', lat_lgb, recall_lgb, -1),
        ('Random Forest', lat_rf, recall_rf, -1),
        ('SVM', lat_svm, recall_svm, -1),
        ('Logistic Reg', lat_logreg, recall_logreg, -1),
        ('Grad Boost', lat_gbc, recall_gbc, -1),
        ('KNN', lat_knn, recall_knn, -1),
        ('Tiny MLP', lat_mlp, recall_mlp, tiny_mlp.count_params()),
        ('Micro-CNN Native', lat_cnn_native, recall_cnn_native, micro_cnn_native.count_params()),
        ('ResNet50', lat_resnet50, recall_resnet50, resnet50_base.count_params()),
        ('MobileNetV2', lat_mobilenet, recall_mobilenet, mobilenetv2.count_params()),
        ('Trunc ResNet', lat_rn, recall_rn, trunc_resnet.count_params()),
    ]
    
    print(f"\n{'Name':15s} | {'Latency (ms)':>12s} | {'Recall':>9s} | {'Size (MB)':>9s} | {'Params':>10s}")
    print("-" * 65)
    for name, lat, rec, params in stats:
        print(f"{name:15s} | {lat:12.3f} | {rec:9.4f} | {sizes_mb[name]:9.2f} | {params:10d}")
        
    # 3. Pareto Frontier (Split into groups)
    lat_configs = [
        ('lat_vs_rec_nn.png', 'NN Models (Base)', ['Tiny MLP', 'Micro-CNN Native', 'ResNet50', 'MobileNetV2']),
        ('lat_vs_rec_tabular.png', 'Tabular Models', ['KMeans', 'LightGBM', 'Random Forest', 'SVM', 'Logistic Reg', 'Grad Boost', 'KNN']),
        ('lat_vs_rec_combined.png', 'All Models', [s[0] for s in stats])
    ]

    all_names = [s[0] for s in stats]
    all_latencies = [s[1] for s in stats]
    all_recalls = [s[2] for s in stats]
    color_map = {
        'KMeans': 'gray', 'LightGBM': 'green', 'Random Forest': 'brown', 'SVM': 'purple',
        'Logistic Reg': 'magenta', 'Grad Boost': 'lime', 'KNN': 'pink',
        'Tiny MLP': 'cyan', 'Micro-CNN Native': 'red', 'ResNet50': 'blue', 
        'MobileNetV2': 'orange', 'Trunc ResNet': 'gray'
    }

    for filename, title_suffix, filter_names in lat_configs:
        plt.figure(figsize=(10, 7))
        
        filtered_indices = [i for i, n in enumerate(all_names) if n in filter_names]
        f_lats = [all_latencies[i] for i in filtered_indices]
        f_recs = [all_recalls[i] for i in filtered_indices]
        f_names = [all_names[i] for i in filtered_indices]
        f_colors = [color_map[n] for n in f_names]

        plt.scatter(f_lats, f_recs, color=f_colors, s=150, edgecolors='k')
        for i, name in enumerate(f_names):
            plt.annotate(name, (f_lats[i], f_recs[i]), textcoords="offset points", xytext=(8,8), fontsize=11)
            
        # Pareto line for this subset
        sorted_idx = np.argsort(f_lats)
        frontier_x, frontier_y = [], []
        max_r = -1
        for i in sorted_idx:
            if f_recs[i] > max_r:
                frontier_x.append(f_lats[i])
                frontier_y.append(f_recs[i])
                max_r = f_recs[i]
                
        plt.xlabel('Inference Latency (ms)', fontsize=12)
        plt.ylabel('Recall Score', fontsize=12)
        plt.title(f'Latency vs Recall ({title_suffix})', fontsize=14)
        plt.legend()
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.savefig(os.path.join(outputs_dir, filename), dpi=300)
        plt.close()
    
    # 4. Grad-CAM on Micro-CNN (using tf-keras-vis)
    print("Generating Grad-CAM saliency maps for spatial anomaly localisation")
    anomaly_paths = df_test[df_test['label'] == 1]['image_filepath'].values[:4]
    try:
        def score_function(output):
            return output[0]
            
        # Conversion to Functional API required as Sequential models lack the 
        # explicit output node naming necessary for backpropagation-based saliency
        functional_model = tf.keras.Model(inputs=micro_cnn_native.inputs, outputs=micro_cnn_native.outputs)
        gradcam = Gradcam(functional_model, model_modifier=ReplaceToLinear(), clone=True)
        fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        for i, p_path in enumerate(anomaly_paths):
            abs_p = os.path.join(project_root, p_path)
            tensor, _ = load_micro_image(abs_p, 1)
            arr = np.expand_dims(tensor.numpy(), axis=0) # (1, 24, 40, 1)
            
            cam = gradcam(score_function, arr, penultimate_layer=-1)[0]
            heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
            
            heatmap_big = cv2.resize(heatmap, (224, 224))
            orig_raw = cv2.imread(abs_p)
            orig_big = cv2.resize(orig_raw, (224, 224))
            out = cv2.addWeighted(orig_big, 0.6, heatmap_big, 0.4, 0)
            
            ax = axes[i//2, i%2]
            ax.imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
            ax.axis('off')
            ax.set_title(f"Micro-CNN Localization #{i+1}")
            
        plt.tight_layout()
        plt.savefig(os.path.join(outputs_dir, 'gradcam_grid.png'), dpi=300)
        plt.close()
    except Exception as e:
        print(f"Failed to generate Grad-CAM: {e}")
        
    # 5. Visualize LightGBM Tree
    print("Generating LightGBM tree visualization")
    try:
        # Create a large figure to ensure the tree branches are legible
        plt.figure(figsize=(30, 20))
        # Plot the first tree (tree_index=0) and include split details
        ax = lgb.plot_tree(lgbm, tree_index=0, figsize=(30, 20), 
                           show_info=['split_gain', 'internal_value', 'internal_count', 'leaf_count'])
        plt.savefig(os.path.join(outputs_dir, 'lgbm_tree_viz.png'), dpi=300, bbox_inches='tight')
        plt.close()
    except Exception as e:
        print(f"Failed to generate LightGBM visualization: {e}")
        
    print("Evaluation matrix complete.")

if __name__ == "__main__":
    main()

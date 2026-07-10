import tensorflow as tf
from tensorflow.keras.layers import (
    Dense, Conv2D, MaxPooling2D, Flatten, InputLayer, Dropout, GlobalAveragePooling2D, GlobalMaxPooling2D,
    BatchNormalization, Activation
)
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.applications import ResNet50, MobileNetV2
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb
import joblib
import os
import cv2
import numpy as np
import pandas as pd
from dataset_utils import get_branch_a_dataset, get_balanced_dataset_from_df, get_dataset_from_df

# Ensure reproducibility
tf.random.set_seed(42)
np.random.seed(42)

for gpu in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(gpu, True)
print("Initialised GPU memory growth for local device(s)")



# ===========================================================================
# Model builders
# ===========================================================================

def build_micro_cnn_native():
    """Architectural baseline for native 24x40 thermal grids (no interpolation)."""
    model = Sequential([
        InputLayer(input_shape=(24, 40, 1)),
        Conv2D(16, kernel_size=(3, 3), padding='same', activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),   
        Conv2D(32, kernel_size=(3, 3), padding='same', activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),   
        Flatten(),
        Dense(64, activation='relu'),
        # Dropout set to 0.5 to mitigate overfitting to sensor-specific thermal noise
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ], name='micro_cnn_native')
    return model


def build_micro_cnn_large():
    """Micro-CNN for bilinear-upscaled 224×224×1 input (interpolation path)."""
    model = Sequential([
        InputLayer(input_shape=(224, 224, 1)),
        Conv2D(16, kernel_size=(3, 3), padding='same', activation='relu'),
        MaxPooling2D(pool_size=(4, 4)),   # → 56×56
        Conv2D(32, kernel_size=(3, 3), padding='same', activation='relu'),
        MaxPooling2D(pool_size=(4, 4)),   # → 14×14
        Conv2D(64, kernel_size=(3, 3), padding='same', activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),   # → 7×7
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ], name='micro_cnn_interp')
    return model


def build_resnet50_base(pooling='avg'):
    """Full ResNet50 base with GAP/GMP head."""
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

    for layer in base_model.layers:
        layer.trainable = False

    if pooling == 'max':
        x = GlobalMaxPooling2D()(base_model.output)
    else:
        x = GlobalAveragePooling2D()(base_model.output)
        
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=base_model.input, outputs=predictions, name='resnet50_base')
    return model


def build_truncated_resnet(pooling='avg'):
    """Truncated ResNet50 (early-layer extraction, stage-2 output)."""
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

    # Chop at conv2_block3_out — low-level edge-detection weights only
    # (deep layers encode dogs/wheels, not thermal blobs)
    early_out = base_model.get_layer('conv2_block3_out').output

    if pooling == 'max':
        x = GlobalMaxPooling2D()(early_out)
    else:
        x = GlobalAveragePooling2D()(early_out)
        
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=base_model.input, outputs=predictions, name='truncated_resnet')

    # Freeze everything up to and including the extraction point
    for layer in base_model.layers:
        layer.trainable = False
        if layer.name == 'conv2_block3_out':
            break

    return model


# ===========================================================================
# Tabular Baseline models
# ===========================================================================

def load_tabular_data(csv_path, max_samples=None):
    df = pd.read_csv(csv_path)
    if max_samples:
        df = df.sample(n=min(max_samples, len(df)), random_state=42)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(csv_path)))
    
    features = []
    labels = []
    #flatten
    for _, row in df.iterrows():
        p = row['image_filepath']
        lbl = row['label']
        abs_p = os.path.join(project_root, p)
        img = cv2.imread(abs_p, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            img = cv2.resize(img, (40, 24)).flatten() / 255.0
            features.append(img)
            labels.append(lbl)
            
    X = np.array(features, dtype=np.float64)
    y = np.array(labels, dtype=np.int32)
    return X, y

def train_tabular_model(model_cls, X, y, model_path, **kwargs):
    if os.path.exists(model_path):
        print(f"Model manifest detected at {model_path}. Skipping fitment.")
        return
        
    print(f"Fitting Tabular Baseline: {model_cls.__name__} (Input: {X.shape[1]}-dim vector)")
    model = model_cls(**kwargs)
    model.fit(X, y)
    joblib.dump(model, model_path)
    print(f"Optimised weights persistence successful: {model_path}")

def train_kmeans(X, output_dir):
    model_path = os.path.join(output_dir, 'kmeans_model.pkl')
    if os.path.exists(model_path):
        print(f"K-Means cluster map exists. Skipping initialisation.")
        return

    print(f"Fitting K-Means to {X.shape[0]} samples (K=2)")
    kmeans = KMeans(n_clusters=2, random_state=42)
    kmeans.fit(X)

    joblib.dump(kmeans, model_path)

def build_tiny_mlp(regularise=False):
    """Optimised MLP for flattened 24x40 thermal input. Optionally with L2 regularization."""
    from tensorflow.keras.layers import BatchNormalization, LeakyReLU
    from tensorflow.keras.regularisers import l2
    
    reg = l2(0.001) if regularise else None
    
    model = Sequential([
        InputLayer(input_shape=(24, 40, 1)),
        Flatten(),
        Dense(256, kernel_initialiser='he_normal', kernel_regulariser=reg),
        BatchNormalization(),
        LeakyReLU(alpha=0.1),
        Dropout(0.4),
        Dense(128, kernel_initialiser='he_normal', kernel_regulariser=reg),
        BatchNormalization(),
        LeakyReLU(alpha=0.1),
        Dropout(0.3),
        Dense(64, kernel_initialiser='he_normal', kernel_regulariser=reg),
        BatchNormalization(),
        LeakyReLU(alpha=0.1),
        Dense(1, activation='sigmoid')
    ], name='tiny_mlp_l2' if regularise else 'tiny_mlp')
    return model


def build_mobilenetv2(pooling='avg'):
    """
    MobileNetV2 fine-tuned with a lightweight GAP/GMP head.
    GAP/GMP is used instead of Flatten to avoid the ~51M-param dense bottleneck
    that arises from the 56x56x256 ResNet feature map.
    Accepts 224×224×3 input — compatible with both preprocessing paths.
    """
    base_model = MobileNetV2(weights='imagenet', include_top=False,
                             input_shape=(224, 224, 3))
    # Freeze the pre-trained backbone
    for layer in base_model.layers:
        layer.trainable = False

    if pooling == 'max':
        x = GlobalMaxPooling2D()(base_model.output)
    else:
        x = GlobalAveragePooling2D()(base_model.output)
        
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.5)(x)
    out = Dense(1, activation='sigmoid')(x)

    return Model(inputs=base_model.input, outputs=out, name='mobilenetv2')


def build_mobilenetv2_truncated(pooling='avg'):
    """
    Truncated MobileNetV2.
    Extracted early to capture geometric edges before heavy spatial compression.
    """
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    early_out = base_model.get_layer('block_7_expand_relu').output
    
    if pooling == 'max':
        x = GlobalMaxPooling2D()(early_out)
    else:
        x = GlobalAveragePooling2D()(early_out)
        
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.5)(x)
    out = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=base_model.input, outputs=out, name='mobilenetv2_trunc')
    
    for layer in base_model.layers:
        layer.trainable = False
        if layer.name == 'block_7_expand_relu':
            break
            
    return model


# ===========================================================================
# Generic training helper
# ===========================================================================

def train_cnn_kfold(model_fn, df, csv_path, batch_size, epochs, save_path, mode, preprocessing, n_splits=5, lr=1e-3, class_weights=None, **model_kwargs):
    """Executes Stratified K-Fold cross-validation to ensure model generalisation across thermal distributions."""
    if os.path.exists(save_path):
        print(f"Archive found for {os.path.basename(save_path)}. Skipping training cycle.")
        return

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    print(f"Executing {n_splits}-Fold CV for {os.path.basename(save_path)}")
    
    for fold, (train_idx, _) in enumerate(skf.split(df, df['label'])):
        print(f"Initialising Fold {fold + 1}/{n_splits}")
        train_df = df.iloc[train_idx]
        
        ds_train, num_h = get_balanced_dataset_from_df(train_df, csv_path, batch_size, mode, preprocessing)
        steps = (num_h * 2) // batch_size
        
        with tf.device('/GPU:0'):
            model = model_fn(**model_kwargs)
            model.compile(
                optimiser=tf.keras.optimizers.Adam(learning_rate=lr),
                loss='binary_crossentropy',
                metrics=['accuracy']
            )
            model.fit(ds_train, epochs=epochs, steps_per_epoch=steps, verbose=1, class_weight=class_weights)
            
            # Final fold 
            if fold == n_splits - 1:
                model.save(save_path)
    
    print(f"Cross-validation complete. Model persistent at {save_path}")

def train_cnn(model_fn, train_ds, steps_per_epoch, epochs, save_path, lr=1e-3):
    """Compile, fit, and save a Keras model, skipping if it already exists. Explicitly runs on GPU if available."""
    if os.path.exists(save_path):
        print(f"Skipping training, model exists: {save_path}")
        return

    # Check if GPU is available
    device = '/GPU:0' if tf.config.list_physical_devices('GPU') else '/CPU:0'
    print(f"--- Training Neural Network on {device} ---")
    
    with tf.device(device):
        model = model_fn()
        model.compile(
            optimiser=tf.keras.optimizers.Adam(learning_rate=lr),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        model.summary()
        model.fit(train_ds, epochs=epochs, steps_per_epoch=steps_per_epoch)
        
    model.save(save_path)
    print(f"Saved → {save_path}\n")


# ===========================================================================
# Main
# ===========================================================================

def main():
    base_dir   = os.path.dirname(os.path.abspath(__file__))
    train_csv  = os.path.join(base_dir, 'data_splits', 'train.csv')
    val_csv    = os.path.join(base_dir, 'data_splits', 'val.csv')
    output_dir = os.path.join(base_dir, 'models')
    os.makedirs(output_dir, exist_ok=True)

    BATCH = 32
    MICRO_EPOCHS  = 10
    RESNET_EPOCHS = 5

    # Combine Train and Val for K-Fold
    df_train = pd.read_csv(train_csv)
    df_val = pd.read_csv(val_csv)
    df_cv = pd.concat([df_train, df_val], ignore_index=True)

    print("\nExecuting Phase 0: Tabular Baseline Training (Flattened 24x40 Input Vector)")
    # Load a max of 20000 samples
    X_tab, y_tab = load_tabular_data(train_csv, max_samples=20000)
    
    train_kmeans(X_tab, output_dir)
    train_tabular_model(SVC, X_tab, y_tab, os.path.join(output_dir, 'svm_model.pkl'), kernel='rbf', random_state=42)
    # CPU for Random Forest
    train_tabular_model(RandomForestClassifier, X_tab, y_tab, os.path.join(output_dir, 'rf_model.pkl'), n_estimators=100, random_state=42, n_jobs=-1)
    # CPU for LightGBM
    train_tabular_model(lgb.LGBMClassifier, X_tab, y_tab, os.path.join(output_dir, 'lgbm_model.pkl'), random_state=42, n_jobs=-1, device_type='cpu')
    # Train new classifiers
    train_tabular_model(LogisticRegression, X_tab, y_tab, os.path.join(output_dir, 'logreg_model.pkl'), random_state=42, max_iter=1000, n_jobs=-1)
    train_tabular_model(GradientBoostingClassifier, X_tab, y_tab, os.path.join(output_dir, 'gbc_model.pkl'), random_state=42)
    train_tabular_model(KNeighborsClassifier, X_tab, y_tab, os.path.join(output_dir, 'knn_model.pkl'), n_jobs=-1)

    # Train Tiny MLP variants
    print("\n--- Training Tiny MLP Variants ---")
    
    # 1. Baseline (already present, but we ensure it is built correctly)
    train_cnn_kfold(
        build_tiny_mlp, df_cv, train_csv, BATCH, MICRO_EPOCHS,
        os.path.join(output_dir, 'tiny_mlp.h5'), mode='micro', preprocessing='padding'
    )

    # 2. Weighted MLP (Prioritise Healthy Class with 1.5x weight)
    print("\nTraining Weighted MLP (prioritizing Healthy class)")
    train_cnn_kfold(
        build_tiny_mlp, df_cv, train_csv, BATCH, MICRO_EPOCHS,
        os.path.join(output_dir, 'tiny_mlp_w.h5'), mode='micro', preprocessing='padding',
        class_weights={0: 1.5, 1: 1.0}
    )

    # 3. L2 Regularised MLP
    print("\nTraining L2 Regularised MLP")
    train_cnn_kfold(
        build_tiny_mlp, df_cv, train_csv, BATCH, MICRO_EPOCHS,
        os.path.join(output_dir, 'tiny_mlp_l2.h5'), mode='micro', preprocessing='padding',
        regularise=True
    )

    # -----------------------------------------------------------------------
    # 1. Micro-CNN — Native (24×40×1)
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("  [1/7]  Micro-CNN  —  Native  (24×40×1) (K-Fold)")
    print("="*60)
    train_cnn_kfold(
        build_micro_cnn_native, df_cv, train_csv, BATCH, MICRO_EPOCHS,
        os.path.join(output_dir, 'micro_cnn_native.h5'), mode='micro', preprocessing='padding'
    )

    # -----------------------------------------------------------------------
    # 2. Micro-CNN — Padded (224×224×1)
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("  [2/7]  Micro-CNN  —  Padded  (224×224×1) (K-Fold)")
    print("="*60)
    train_cnn_kfold(
        build_micro_cnn_large, df_cv, train_csv, BATCH, MICRO_EPOCHS,
        os.path.join(output_dir, 'micro_cnn_padded.h5'), mode='micro', preprocessing='padding_224'
    )

    # -----------------------------------------------------------------------
    # 3. Micro-CNN — Bilinear Interpolation (224×224×1)
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("  [3/7]  Micro-CNN  —  Bilinear Interpolation  (224×224×1) (K-Fold)")
    print("="*60)
    train_cnn_kfold(
        build_micro_cnn_large, df_cv, train_csv, BATCH, MICRO_EPOCHS,
        os.path.join(output_dir, 'micro_cnn_interp.h5'), mode='micro', preprocessing='interpolation'
    )

    # -----------------------------------------------------------------------
    # 4. Base ResNet50 — Zero-Padding (224×224×3)
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("  [4/11]  Base ResNet50  —  Zero-Padding  (224×224×3) (K-Fold)")
    print("="*60)
    train_cnn_kfold(
        lambda: build_resnet50_base(pooling='max'), df_cv, train_csv, BATCH, RESNET_EPOCHS,
        os.path.join(output_dir, 'resnet50_base_padded.h5'), mode='resnet', preprocessing='padding', lr=1e-4
    )

    # -----------------------------------------------------------------------
    # 5. Base ResNet50 — Bilinear Interpolation (224×224×3)
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("  [5/11]  Base ResNet50  —  Bilinear Interpolation  (224×224×3) (K-Fold)")
    print("="*60)
    train_cnn_kfold(
        build_resnet50_base, df_cv, train_csv, BATCH, RESNET_EPOCHS,
        os.path.join(output_dir, 'resnet50_base_interp.h5'), mode='resnet', preprocessing='interpolation', lr=1e-4
    )

    # -----------------------------------------------------------------------
    # 6. Truncated ResNet50 — Zero-Padding (224×224×3)
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("  [6/11]  Truncated ResNet50  —  Zero-Padding  (224×224×3) (K-Fold)")
    print("="*60)
    train_cnn_kfold(
        lambda: build_truncated_resnet(pooling='max'), df_cv, train_csv, BATCH, RESNET_EPOCHS,
        os.path.join(output_dir, 'truncated_resnet_padded.h5'), mode='resnet', preprocessing='padding', lr=1e-4
    )

    # -----------------------------------------------------------------------
    # 7. Truncated ResNet50 — Bilinear Interpolation (224×224×3)
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("  [7/11]  Truncated ResNet50  —  Bilinear Interpolation  (224×224×3) (K-Fold)")
    print("="*60)
    train_cnn_kfold(
        build_truncated_resnet, df_cv, train_csv, BATCH, RESNET_EPOCHS,
        os.path.join(output_dir, 'truncated_resnet_interp.h5'), mode='resnet', preprocessing='interpolation', lr=1e-4
    )

    # -----------------------------------------------------------------------
    # 8. MobileNetV2 Base — Zero-Padding (224×224×3)
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("  [8/11]  MobileNetV2 Base  —  Zero-Padding  (224×224×3) (K-Fold)")
    print("="*60)
    train_cnn_kfold(
        lambda: build_mobilenetv2(pooling='max'), df_cv, train_csv, BATCH, RESNET_EPOCHS,
        os.path.join(output_dir, 'mobilenetv2_padded.h5'), mode='resnet', preprocessing='padding', lr=1e-4
    )

    # -----------------------------------------------------------------------
    # 9. MobileNetV2 Base — Bilinear Interpolation (224×224×3)
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("  [9/11]  MobileNetV2 Base  —  Bilinear Interpolation  (224×224×3) (K-Fold)")
    print("="*60)
    train_cnn_kfold(
        build_mobilenetv2, df_cv, train_csv, BATCH, RESNET_EPOCHS,
        os.path.join(output_dir, 'mobilenetv2_interp.h5'), mode='resnet', preprocessing='interpolation', lr=1e-4
    )

    # -----------------------------------------------------------------------
    # 10. Truncated MobileNetV2 — Zero-Padding (224×224×3)
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("  [10/11]  Truncated MobileNetV2  —  Zero-Padding  (224×224×3) (K-Fold)")
    print("="*60)
    train_cnn_kfold(
        lambda: build_mobilenetv2_truncated(pooling='max'), df_cv, train_csv, BATCH, RESNET_EPOCHS,
        os.path.join(output_dir, 'mobilenetv2_trunc_padded.h5'), mode='resnet', preprocessing='padding', lr=1e-4
    )

    # -----------------------------------------------------------------------
    # 11. Truncated MobileNetV2 — Bilinear Interpolation (224×224×3)
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("  [11/11]  Truncated MobileNetV2  —  Bilinear Interpolation  (224×224×3) (K-Fold)")
    print("="*60)
    train_cnn_kfold(
        build_mobilenetv2_truncated, df_cv, train_csv, BATCH, RESNET_EPOCHS,
        os.path.join(output_dir, 'mobilenetv2_trunc_interp.h5'), mode='resnet', preprocessing='interpolation', lr=1e-4
    )


    print("\n✓ All 11 CNN variants trained and saved to models/")


if __name__ == "__main__":
    main()

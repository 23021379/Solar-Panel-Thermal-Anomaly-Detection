import tensorflow as tf
import pandas as pd
import numpy as np
import os
from sklearn.utils.class_weight import compute_class_weight

# ---------------------------------------------------------------------------
# Loaders — Zero-Padding branch (original)
# ---------------------------------------------------------------------------

def load_micro_image(image_path, label):
    """Native 24×40×1 thermal input — no interpolation."""
    img = tf.io.read_file(image_path)
    img = tf.image.decode_jpeg(img, channels=1)  # (40, 24, 1)
    # Rotate so spatial layout is (24, 40, 1)
    img = tf.image.rot90(img, k=1)
    img = tf.cast(img, tf.float32) / 255.0
    return img, label

def load_resnet_image(image_path, label):
    """Zero-pad 40×24 → 224×224 (preserves spatial frequency)."""
    img = tf.io.read_file(image_path)
    img = tf.image.decode_jpeg(img, channels=1)  # (40, 24, 1)
    img = tf.image.pad_to_bounding_box(img, 92, 100, 224, 224)
    img = tf.image.grayscale_to_rgb(img)
    img = tf.cast(img, tf.float32) / 255.0
    return img, label

def load_padded_micro_image(image_path, label):
    """Zero-pad 40×24 → 224×224×1 for Micro-CNN padded variant."""
    img = tf.io.read_file(image_path)
    img = tf.image.decode_jpeg(img, channels=1)  # (40, 24, 1)
    img = tf.image.pad_to_bounding_box(img, 92, 100, 224, 224)
    img = tf.cast(img, tf.float32) / 255.0
    return img, label

# ---------------------------------------------------------------------------
# Loaders — Bilinear Interpolation branch (new)
# ---------------------------------------------------------------------------

def load_interpolated_micro_image(image_path, label):
    """Bilinear-resize 24×40 → 224×224×1 for Micro-CNN interpolation variant."""
    img = tf.io.read_file(image_path)
    img = tf.image.decode_jpeg(img, channels=1)  # (40, 24, 1)
    img = tf.image.rot90(img, k=1)               # (24, 40, 1)
    img = tf.image.resize(img, [224, 224], method='bilinear')
    img = tf.cast(img, tf.float32) / 255.0
    return img, label

def load_interpolated_resnet_image(image_path, label):
    """Bilinear-resize 24×40 → 224×224×3 for ResNet interpolation variant."""
    img = tf.io.read_file(image_path)
    img = tf.image.decode_jpeg(img, channels=1)  # (40, 24, 1)
    img = tf.image.rot90(img, k=1)               # (24, 40, 1)
    img = tf.image.resize(img, [224, 224], method='bilinear')
    img = tf.image.grayscale_to_rgb(img)
    img = tf.cast(img, tf.float32) / 255.0
    return img, label

# ---------------------------------------------------------------------------
# Loader routing helpers
# ---------------------------------------------------------------------------

def _get_loader(mode, preprocessing):
    """Return the correct (load_fn, aug_fn) pair for the given mode/preprocessing."""
    if mode == 'micro':
        if preprocessing == 'interpolation':
            return load_interpolated_micro_image, augment_micro_large
        elif preprocessing == 'padding_224':
            return load_padded_micro_image, augment_micro_large
        else:  # 'padding' (default)
            return load_micro_image, augment_micro
    else:  # 'resnet'
        if preprocessing == 'interpolation':
            return load_interpolated_resnet_image, augment_resnet
        else:  # 'padding' (default)
            return load_resnet_image, augment_resnet

# ---------------------------------------------------------------------------
# Augmentation functions
# ---------------------------------------------------------------------------

def augment_micro(image, label):
    """Augmentation for native 24×40 images."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    # Only 180-degree rotation keeps shape identical within a batch
    if tf.random.uniform([]) > 0.5:
        image = tf.image.rot90(image, k=2)
    return image, label

def augment_micro_large(image, label):
    """Augmentation for upscaled 224×224 micro images."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    if tf.random.uniform([]) > 0.5:
        image = tf.image.rot90(image, k=2)
    return image, label

def augment_resnet(image, label):
    """Augmentation for 224×224 resnet-sized images."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    if tf.random.uniform([]) > 0.5:
        image = tf.image.rot90(image, k=2)
    return image, label

# ---------------------------------------------------------------------------
# Dataset builders
# ---------------------------------------------------------------------------

def get_dataset(csv_path, batch_size=32, shuffle=False, mode='micro', preprocessing='padding'):
    """
    Load images eagerly into numpy arrays.

    Args:
        mode:           'micro' | 'resnet'
        preprocessing:  'padding' (default, original behaviour) | 'interpolation'
    """
    df = pd.read_csv(csv_path)
    base_dir = os.path.dirname(os.path.abspath(csv_path))
    project_root = os.path.dirname(base_dir)

    load_fn, _ = _get_loader(mode, preprocessing)

    X, Y = [], []
    for _, row in df.iterrows():
        abs_p = os.path.join(project_root, row['image_filepath'])
        try:
            tensor, label = load_fn(abs_p, row['label'])
            X.append(tensor.numpy())
            Y.append(label)
        except tf.errors.InvalidArgumentError:
            pass  # drop corrupt images

    X = np.array(X, dtype=np.float32)
    Y = np.array(Y, dtype=np.int32)

    if shuffle:
        idx = np.random.permutation(len(X))
        X, Y = X[idx], Y[idx]

    return X, Y


def get_branch_a_dataset(csv_path, batch_size=32, mode='micro', preprocessing='padding'):
    """
    Infinite, balanced tf.data pipeline using oversampling + augmentation.

    Args:
        mode:           'micro' | 'resnet'
        preprocessing:  'padding' (default, original behaviour) | 'interpolation'

    Returns:
        (dataset, num_healthy_samples)
    """
    df = pd.read_csv(csv_path)
    base_dir = os.path.dirname(os.path.abspath(csv_path))
    project_root = os.path.dirname(base_dir)

    healthy_df = df[df['label'] == 0]
    anomaly_df = df[df['label'] == 1]

    healthy_paths  = [os.path.join(project_root, p) for p in healthy_df['image_filepath']]
    healthy_labels = healthy_df['label'].values.astype(np.int32)
    anomaly_paths  = [os.path.join(project_root, p) for p in anomaly_df['image_filepath']]
    anomaly_labels = anomaly_df['label'].values.astype(np.int32)

    load_fn, aug_fn = _get_loader(mode, preprocessing)

    ds_healthy = (
        tf.data.Dataset.from_tensor_slices((healthy_paths, healthy_labels))
        .repeat()
        .shuffle(len(healthy_paths))
        .map(load_fn, num_parallel_calls=tf.data.AUTOTUNE)
    )
    ds_anomaly = (
        tf.data.Dataset.from_tensor_slices((anomaly_paths, anomaly_labels))
        .repeat()
        .shuffle(len(anomaly_paths))
        .map(load_fn, num_parallel_calls=tf.data.AUTOTUNE)
        .map(aug_fn, num_parallel_calls=tf.data.AUTOTUNE)
    )

    # Infinite balanced stream — avoids stop_on_empty_dataset deadlocks
    ds_combined = tf.data.Dataset.sample_from_datasets([ds_healthy, ds_anomaly], weights=[0.5, 0.5])
    return ds_combined.batch(batch_size).prefetch(tf.data.AUTOTUNE), len(healthy_paths)


def get_balanced_dataset_from_df(df, csv_path, batch_size=32, mode='micro', preprocessing='padding'):
    """
    Infinite, balanced tf.data pipeline from a provided DataFrame.
    Reference for csv_path is used to find the project root.
    """
    base_dir = os.path.dirname(os.path.abspath(csv_path))
    project_root = os.path.dirname(base_dir)

    healthy_df = df[df['label'] == 0]
    anomaly_df = df[df['label'] == 1]

    healthy_paths  = [os.path.join(project_root, p) for p in healthy_df['image_filepath']]
    healthy_labels = healthy_df['label'].values.astype(np.int32)
    anomaly_paths  = [os.path.join(project_root, p) for p in anomaly_df['image_filepath']]
    anomaly_labels = anomaly_df['label'].values.astype(np.int32)

    load_fn, aug_fn = _get_loader(mode, preprocessing)

    ds_healthy = (
        tf.data.Dataset.from_tensor_slices((healthy_paths, healthy_labels))
        .repeat()
        .shuffle(len(healthy_paths))
        .map(load_fn, num_parallel_calls=tf.data.AUTOTUNE)
    )
    ds_anomaly = (
        tf.data.Dataset.from_tensor_slices((anomaly_paths, anomaly_labels))
        .repeat()
        .shuffle(len(anomaly_paths))
        .map(load_fn, num_parallel_calls=tf.data.AUTOTUNE)
        .map(aug_fn, num_parallel_calls=tf.data.AUTOTUNE)
    )

    ds_combined = tf.data.Dataset.sample_from_datasets([ds_healthy, ds_anomaly], weights=[0.5, 0.5])
    return ds_combined.batch(batch_size).prefetch(tf.data.AUTOTUNE), len(healthy_paths)


def get_dataset_from_df(df, csv_path, mode='micro', preprocessing='padding'):
    """Eagerly load images into numpy arrays from a provided DataFrame."""
    base_dir = os.path.dirname(os.path.abspath(csv_path))
    project_root = os.path.dirname(base_dir)
    load_fn, _ = _get_loader(mode, preprocessing)

    X, Y = [], []
    for _, row in df.iterrows():
        abs_p = os.path.join(project_root, row['image_filepath'])
        try:
            tensor, label = load_fn(abs_p, row['label'])
            X.append(tensor.numpy())
            Y.append(label)
        except tf.errors.InvalidArgumentError:
            pass

    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.int32)


def get_class_weights(csv_path):
    df = pd.read_csv(csv_path)
    y = df['label'].values
    weights = compute_class_weight(class_weight='balanced', classes=np.unique(y), y=y)
    return dict(enumerate(weights))

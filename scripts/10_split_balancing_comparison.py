import os
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import recall_score, precision_score, accuracy_score, precision_recall_curve, auc
import traceback

physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    try:
        for gpu in physical_devices:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(f"GPU Error: {e}")

def create_temp_csv(df, prefix):
    temp_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_splits", f"temp_{prefix}_{np.random.randint(10000)}.csv")
    df.to_csv(temp_path, index=False)
    return temp_path

def evaluate_predictions(y_true, y_prob):
    y_pred = (y_prob > 0.5).astype(int)
    p, r, _ = precision_recall_curve(y_true, y_prob)
    return {
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Accuracy': accuracy_score(y_true, y_pred),
        'PR-AUC': auc(r, p)
    }

def train_and_eval(train_df, val_df, test_csv, name, epochs=3):
    print(f"\n[{name}] Initialising training pipeline...")
    
    train_csv_temp = create_temp_csv(train_df, "train")
    val_csv_temp = create_temp_csv(val_df, "val")
    
    from dataset_utils import get_dataset
    # Force shuffle for train, no shuffle for val/test
    X_train, Y_train = get_dataset(train_csv_temp, batch_size=32, shuffle=True, mode='micro', preprocessing='padding')
    X_val, Y_val = get_dataset(val_csv_temp, batch_size=32, shuffle=False, mode='micro', preprocessing='padding')
    X_test, Y_test = get_dataset(test_csv, batch_size=32, shuffle=False, mode='micro', preprocessing='padding')
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_models", os.path.join(base_dir, "03_train_models.py"))
    train_models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_models)
    
    model = train_models.build_micro_cnn_native()
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    print(f"[{name}] Training for {epochs} epochs...")
    model.fit(X_train, Y_train, epochs=epochs, batch_size=32, validation_data=(X_val, Y_val), verbose=1)
    
    print(f"[{name}] Evaluating on test set...")
    df_test = pd.read_csv(test_csv)
    preds_proba = model.predict(X_test, batch_size=32).flatten()
    
    metrics = evaluate_predictions(df_test['label'].values, preds_proba)
    metrics['Method'] = name
    
    os.remove(train_csv_temp)
    os.remove(val_csv_temp)
    tf.keras.backend.clear_session()
    
    return metrics

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    train_csv = os.path.join(base_dir, 'data_splits', 'train.csv')
    val_csv = os.path.join(base_dir, 'data_splits', 'val.csv')
    test_csv = os.path.join(base_dir, 'data_splits', 'test.csv')
    
    out_dir = os.path.join(base_dir, 'outputs', 'split_comparison')
    os.makedirs(out_dir, exist_ok=True)
    
    df_train = pd.read_csv(train_csv)
    df_val = pd.read_csv(val_csv)
    df_cv = pd.concat([df_train, df_val], ignore_index=True)
    
    all_results = []
    
    # 1. Standard Random Split (Baseline)
    res = train_and_eval(df_train, df_val, test_csv, "1. Standard Random Split")
    all_results.append(res)
    
    # 2. Hard Under-sampling (Train split only)
    anomalies = df_train[df_train['label'] == 1]
    healthy = df_train[df_train['label'] == 0].sample(n=len(anomalies), random_state=42)
    df_train_under = pd.concat([anomalies, healthy]).sample(frac=1, random_state=42)
    res = train_and_eval(df_train_under, df_val, test_csv, "2. Hard Under-sampling")
    all_results.append(res)
    
    # 3. Over-sampling (Train split only)
    healthy_full = df_train[df_train['label'] == 0]
    anomalies_full = df_train[df_train['label'] == 1].sample(n=len(healthy_full), replace=True, random_state=42)
    df_train_over = pd.concat([healthy_full, anomalies_full]).sample(frac=1, random_state=42)
    res = train_and_eval(df_train_over, df_val, test_csv, "3. Over-sampling (Inflation)")
    all_results.append(res)
    
    # 4. Stratified K-Fold (avg of 2 folds for speed/demonstration)
    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
    fold_metrics = []
    for i, (train_idx, val_idx) in enumerate(skf.split(df_cv, df_cv['label'])):
        fold_train = df_cv.iloc[train_idx]
        fold_val = df_cv.iloc[val_idx]
        f_res = train_and_eval(fold_train, fold_val, test_csv, f"4. Stratified K-Fold (Fold {i+1})")
        fold_metrics.append(f_res)
    
    avg_kfold = {
        'Method': '4. Stratified K-Fold (Avg)',
        'Recall': np.mean([x['Recall'] for x in fold_metrics]),
        'Precision': np.mean([x['Precision'] for x in fold_metrics]),
        'Accuracy': np.mean([x['Accuracy'] for x in fold_metrics]),
        'PR-AUC': np.mean([x['PR-AUC'] for x in fold_metrics])
    }
    all_results.append(avg_kfold)
    
    # 5. Group K-Fold (Using simulated group based on string hash length for demonstration)
    # In reality, this would use a 'flight_id' or 'array_id'
    df_cv['simulated_group'] = df_cv['image_filepath'].apply(lambda x: len(x) % 10)
    gkf = GroupKFold(n_splits=2)
    gfold_metrics = []
    for i, (train_idx, val_idx) in enumerate(gkf.split(df_cv, df_cv['label'], groups=df_cv['simulated_group'])):
        fold_train = df_cv.iloc[train_idx]
        fold_val = df_cv.iloc[val_idx]
        gf_res = train_and_eval(fold_train, fold_val, test_csv, f"5. Group K-Fold (Fold {i+1})")
        gfold_metrics.append(gf_res)
        
    avg_gkf = {
        'Method': '5. Group K-Fold (Avg)',
        'Recall': np.mean([x['Recall'] for x in gfold_metrics]),
        'Precision': np.mean([x['Precision'] for x in gfold_metrics]),
        'Accuracy': np.mean([x['Accuracy'] for x in gfold_metrics]),
        'PR-AUC': np.mean([x['PR-AUC'] for x in gfold_metrics])
    }
    all_results.append(avg_gkf)
    
    final_df = pd.DataFrame(all_results)
    print("\n\n=== COMPREHENSIVE SPLIT TECHNIQUE COMPARISON ===")
    print(final_df.to_string(index=False))
    
    final_df.to_csv(os.path.join(out_dir, 'split_methodology_comparison.csv'), index=False)

if __name__ == '__main__':
    main()

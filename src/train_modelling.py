# train_modelling_FIXED.py

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import dump, load
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report)
from sklearn.model_selection import StratifiedKFold, train_test_split
from pyswarms.single.global_best import GlobalBestPSO

# Konfigurasi
RESULT_DIR = 'result/scenarios'
MODEL_DIR = 'model/scenarios'
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def calculate_metrics(y_true, y_pred):
    """Hitung metrik evaluasi"""
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0)
    }

def plot_confusion_matrix(y_true, y_pred, title, filename):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['Ringan', 'Sedang', 'Berat'],
                yticklabels=['Ringan', 'Sedang', 'Berat'])
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title(title)
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, filename), dpi=300, bbox_inches='tight')
    plt.close()

def print_results(scenario_name, train_metrics, test_metrics, y_test, y_pred_test, cv_metrics=None):
    """Print hasil evaluasi dengan classification report per-kelas"""
    print(f"\n{'='*80}")
    print(f"HASIL: {scenario_name}")
    print(f"{'='*80}")
    
    print(f"\n[TRAIN SET]")
    print(f"  Accuracy  : {train_metrics['accuracy']*100:.2f}%")
    print(f"  Precision : {train_metrics['precision']*100:.2f}%")
    print(f"  Recall    : {train_metrics['recall']*100:.2f}%")
    print(f"  F1-Score  : {train_metrics['f1_score']*100:.2f}%")
    
    print(f"\n[TEST SET]")
    print(f"  Accuracy  : {test_metrics['accuracy']*100:.2f}%")
    print(f"  Precision : {test_metrics['precision']*100:.2f}%")
    print(f"  Recall    : {test_metrics['recall']*100:.2f}%")
    print(f"  F1-Score  : {test_metrics['f1_score']*100:.2f}%")
    
    # Classification Report Per-Kelas
    print(f"\n[CLASSIFICATION REPORT PER-KELAS]")
    print(classification_report(y_test, y_pred_test, 
                                target_names=['Cemar Ringan', 'Cemar Sedang', 'Cemar Berat'],
                                zero_division=0))
    
    # Confusion Matrix (dalam bentuk tabel)
    cm = confusion_matrix(y_test, y_pred_test)
    print(f"[CONFUSION MATRIX]")
    print(f"                  Predicted")
    print(f"              Ringan  Sedang  Berat")
    print(f"  Ringan      {cm[0,0]:>6}  {cm[0,1]:>6}  {cm[0,2]:>6}")
    print(f"  Sedang      {cm[1,0]:>6}  {cm[1,1]:>6}  {cm[1,2]:>6}")
    print(f"  Berat       {cm[2,0]:>6}  {cm[2,1]:>6}  {cm[2,2]:>6}")
    
    if cv_metrics:
        print(f"\n[CROSS-VALIDATION (5-Fold)]")
        print(f"  Avg Accuracy  : {cv_metrics['accuracy']*100:.2f}% | {cv_metrics['accuracy_std']*100:.2f}%")
        print(f"  Avg Precision : {cv_metrics['precision']*100:.2f}% | {cv_metrics['precision_std']*100:.2f}%")
        print(f"  Avg Recall    : {cv_metrics['recall']*100:.2f}% | {cv_metrics['recall_std']*100:.2f}%")
        print(f"  Avg F1-Score  : {cv_metrics['f1_score']*100:.2f}% | {cv_metrics['f1_score_std']*100:.2f}%")
    
    print(f"{'='*80}\n")

# =============================================================================
# CROSS-VALIDATION
# =============================================================================

def stratified_kfold_cv(X, y, model_params, n_folds=5):
    """Stratified K-Fold Cross Validation"""
    print(f"\n[CROSS-VALIDATION] {n_folds}-Fold Stratified")
    
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_metrics = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_train_fold = X.iloc[train_idx]
        X_val_fold = X.iloc[val_idx]
        y_train_fold = y.iloc[train_idx]
        y_val_fold = y.iloc[val_idx]
        
        model = RandomForestClassifier(**model_params)
        model.fit(X_train_fold, y_train_fold)
        
        y_pred = model.predict(X_val_fold)
        metrics = calculate_metrics(y_val_fold, y_pred)
        fold_metrics.append(metrics)
        
        print(f"  Fold {fold_idx}: Acc={metrics['accuracy']*100:.2f}%")
    
    # Hitung rata-rata dan std
    cv_results = {}
    for key in fold_metrics[0].keys():
        values = [m[key] for m in fold_metrics]
        cv_results[key] = np.mean(values)
        cv_results[f"{key}_std"] = np.std(values)
    
    return cv_results

# =============================================================================
# SCENARIO 1: BASELINE RF
# =============================================================================

def train_scenario1_baseline_rf():
    """SKENARIO 1: Baseline Random Forest"""
    print("\n" + "="*80)
    print("SKENARIO 1: BASELINE RANDOM FOREST")
    print("="*80)
    
    # Load data
    data = load('data/processed_improved/data_improved_24param.pkl')
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    X_train_original = data['X_train_original']
    y_train_original = data['y_train_original']
    features = data['features']
    
    print(f"Features: {len(features)}")
    print(f"Train (SMOTE): {X_train.shape}")
    print(f"Test: {X_test.shape}")
    
    # Hyperparameter default
    model_params = {
        'n_estimators': 100,
        'random_state': 42,
        'n_jobs': -1
    }
    
    # Cross-validation (gunakan data original)
    cv_results = stratified_kfold_cv(X_train_original, y_train_original, model_params)
    
    # Final training (gunakan data SMOTE)
    print(f"\n[FINAL TRAINING]")
    final_model = RandomForestClassifier(**model_params)
    final_model.fit(X_train, y_train)
    
    # Evaluasi
    y_pred_train = final_model.predict(X_train)
    y_pred_test = final_model.predict(X_test)
    
    train_metrics = calculate_metrics(y_train, y_pred_train)
    test_metrics = calculate_metrics(y_test, y_pred_test)
    
    print_results("Scenario 1 - Baseline RF", train_metrics, test_metrics, y_test, y_pred_test, cv_results)
    
    plot_confusion_matrix(y_test, y_pred_test, 
                         'Confusion Matrix - Baseline RF',
                         'cm_scenario1_baseline_rf.png')
    
    # Simpan model
    final_model.selected_features = features
    final_model.scaler = data['scaler']
    final_model.imputer = data['imputer']
    
    model_path = os.path.join(MODEL_DIR, 'model_scenario1_baseline_rf.pkl')
    dump(final_model, model_path)
    print(f"Model saved: {model_path}")
    
    return train_metrics, test_metrics, cv_results, final_model

# =============================================================================
# SCENARIO 2: RF + PSO (Hyperparameter Only)
# =============================================================================

def train_scenario2_rf_pso_hp_only():
    """SKENARIO 2: Random Forest + PSO (Hyperparameter Only)"""
    print("\n" + "="*80)
    print("SKENARIO 2: RF + PSO (HYPERPARAMETER ONLY)")
    print("="*80)
    
    # Load data
    data = load('data/processed_improved/data_improved_24param.pkl')
    
    X_train_smote = data['X_train']
    y_train_smote = data['y_train']
    X_train_original = data['X_train_original']
    y_train_original = data['y_train_original']
    X_test = data['X_test']
    y_test = data['y_test']
    features = data['features']
    
    print(f"Features: ALL {len(features)} (no feature selection)")
    
    # PSO optimization (gunakan data original)
    print(f"\n[PSO OPTIMIZATION]")
    X_train_pso, X_val_pso, y_train_pso, y_val_pso = train_test_split(
        X_train_original, y_train_original, test_size=0.2, random_state=42, stratify=y_train_original
    )
    
    # Setup PSO - 4 dimensi (hyperparameters)
    dimensions = 4
    min_bound = np.array([50, 5, 2, 1])
    max_bound = np.array([300, 20, 20, 10])
    bounds = (min_bound, max_bound)
    options = {'c1': 2.0, 'c2': 2.0, 'w': 0.9}
    
    def objective_function(particles, X_train_raw, y_train_raw, X_val_raw, y_val_raw):
        costs = []
        for particle in particles:
            n_estimators = int(np.clip(particle[0], 50, 300))
            max_depth = int(np.clip(particle[1], 5, 20))
            min_samples_split = int(np.clip(particle[2], 2, 20))
            min_samples_leaf = int(np.clip(particle[3], 1, 10))
            
            model = RandomForestClassifier(
                n_estimators=n_estimators, max_depth=max_depth,
                min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                random_state=42, n_jobs=-1
            )
            model.fit(X_train_raw, y_train_raw)
            acc = accuracy_score(y_val_raw, model.predict(X_val_raw))
            costs.append(1.0 - acc)
        return np.array(costs)
    
    np.random.seed(42)
    optimizer = GlobalBestPSO(n_particles=20, dimensions=dimensions, options=options, bounds=bounds)
    
    print(f"Running PSO (20 particles, 30 iterations)...")
    cost, pos = optimizer.optimize(
        objective_function, iters=30,
        X_train_raw=X_train_pso, y_train_raw=y_train_pso,
        X_val_raw=X_val_pso, y_val_raw=y_val_pso
    )
    
    # Best hyperparameters
    best_params = {
        'n_estimators': int(np.clip(pos[0], 50, 300)),
        'max_depth': int(np.clip(pos[1], 5, 20)),
        'min_samples_split': int(np.clip(pos[2], 2, 20)),
        'min_samples_leaf': int(np.clip(pos[3], 1, 10)),
        'random_state': 42,
        'n_jobs': -1
    }
    
    print(f"\n[BEST HYPERPARAMETERS]")
    for key, val in best_params.items():
        if key not in ['random_state', 'n_jobs']:
            print(f"  {key}: {val}")
    print(f"  Best Val Accuracy: {(1-cost)*100:.2f}%")
    
    # Cross-validation
    cv_results = stratified_kfold_cv(X_train_original, y_train_original, best_params)
    
    # Final training
    print(f"\n[FINAL TRAINING]")
    final_model = RandomForestClassifier(**best_params)
    final_model.fit(X_train_smote, y_train_smote)
    
    y_pred_train = final_model.predict(X_train_smote)
    y_pred_test = final_model.predict(X_test)
    
    train_metrics = calculate_metrics(y_train_smote, y_pred_train)
    test_metrics = calculate_metrics(y_test, y_pred_test)
    
    print_results("Scenario 2 - RF + PSO (HP Only)", train_metrics, test_metrics, y_test, y_pred_test, cv_results)
    
    plot_confusion_matrix(y_test, y_pred_test,
                         'Confusion Matrix - RF + PSO (HP Only)',
                         'cm_scenario2_rf_pso_hp_only.png')
    
    # Simpan model
    final_model.selected_features = features
    final_model.scaler = data['scaler']
    final_model.imputer = data['imputer']
    final_model.best_hyperparameters = best_params
    
    model_path = os.path.join(MODEL_DIR, 'model_scenario2_rf_pso_hp_only.pkl')
    dump(final_model, model_path)
    print(f"Model saved: {model_path}")
    
    return train_metrics, test_metrics, cv_results, final_model

# =============================================================================
# SCENARIO 3: RF + PSO (Hyperparameter + Feature Selection)
# =============================================================================

def train_scenario3_rf_pso():
    """SKENARIO 3: RF + PSO (Hyperparameter + Feature Selection)"""
    print("\n" + "="*80)
    print("SKENARIO 3: RF + PSO (HP + FEATURE SELECTION)")
    print("="*80)
    
    # Load data
    data = load('data/processed_improved/data_improved_24param.pkl')
    
    X_train_smote = data['X_train']
    y_train_smote = data['y_train']
    X_train_original = data['X_train_original']
    y_train_original = data['y_train_original']
    X_test = data['X_test']
    y_test = data['y_test']
    features = data['features']
    n_features = len(features)
    
    # PSO optimization
    print(f"\n[PSO OPTIMIZATION]")
    X_train_pso, X_val_pso, y_train_pso, y_val_pso = train_test_split(
        X_train_original, y_train_original, test_size=0.2, random_state=42, stratify=y_train_original
    )
    
    # Setup PSO - 4 HP + n features
    dimensions = 4 + n_features
    min_bound = np.array([50, 5, 2, 1] + [0.0] * n_features)
    max_bound = np.array([300, 20, 20, 10] + [1.0] * n_features)
    bounds = (min_bound, max_bound)
    options = {'c1': 2.0, 'c2': 2.0, 'w': 0.9}
    
    def objective_function(particles, X_train_raw, y_train_raw, X_val_raw, y_val_raw, feature_names):
        costs = []
        for particle in particles:
            n_estimators = int(np.clip(particle[0], 50, 300))
            max_depth = int(np.clip(particle[1], 5, 20))
            min_samples_split = int(np.clip(particle[2], 2, 20))
            min_samples_leaf = int(np.clip(particle[3], 1, 10))
            
            feature_mask = (particle[4:] > 0.5).astype(int)
            n_selected = np.sum(feature_mask)
            
            if n_selected == 0:
                costs.append(1.0)
                continue
            
            selected_cols = [feature_names[i] for i, m in enumerate(feature_mask) if m == 1]
            X_train_subset = X_train_raw[selected_cols]
            X_val_subset = X_val_raw[selected_cols]
            
            model = RandomForestClassifier(
                n_estimators=n_estimators, max_depth=max_depth,
                min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                random_state=42, n_jobs=-1
            )
            model.fit(X_train_subset, y_train_raw)
            acc = accuracy_score(y_val_raw, model.predict(X_val_subset))
            
            feature_penalty = 0.005 * (n_selected / len(feature_names))
            cost = (1.0 - acc) + feature_penalty
            costs.append(cost)
        
        return np.array(costs)
    
    np.random.seed(42)
    optimizer = GlobalBestPSO(n_particles=20, dimensions=dimensions, options=options, bounds=bounds)
    
    print(f"Running PSO (20 particles, 30 iterations)...")
    cost, pos = optimizer.optimize(
        objective_function, iters=30,
        X_train_raw=X_train_pso, y_train_raw=y_train_pso,
        X_val_raw=X_val_pso, y_val_raw=y_val_pso,
        feature_names=features
    )
    
    # Best parameters
    best_params = {
        'n_estimators': int(np.clip(pos[0], 50, 300)),
        'max_depth': int(np.clip(pos[1], 5, 20)),
        'min_samples_split': int(np.clip(pos[2], 2, 20)),
        'min_samples_leaf': int(np.clip(pos[3], 1, 10)),
        'random_state': 42,
        'n_jobs': -1
    }
    
    feature_mask = (pos[4:] > 0.5).astype(int)
    selected_features = [features[i] for i, m in enumerate(feature_mask) if m == 1]
    
    if len(selected_features) == 0:
        selected_features = features
    
    print(f"\n[BEST PARAMETERS]")
    for key, val in best_params.items():
        if key not in ['random_state', 'n_jobs']:
            print(f"  {key}: {val}")
    print(f"  Selected Features: {len(selected_features)}/{n_features}")
    print(f"  Best Val Accuracy: {(1-cost)*100:.2f}%")
    
    # Filter data dengan selected features
    X_train_original_selected = X_train_original[selected_features]
    X_train_smote_selected = X_train_smote[selected_features]
    X_test_selected = X_test[selected_features]
    
    # Cross-validation
    cv_results = stratified_kfold_cv(X_train_original_selected, y_train_original, best_params)
    
    # Final training
    print(f"\n[FINAL TRAINING]")
    final_model = RandomForestClassifier(**best_params)
    final_model.fit(X_train_smote_selected, y_train_smote)
    
    y_pred_train = final_model.predict(X_train_smote_selected)
    y_pred_test = final_model.predict(X_test_selected)
    
    train_metrics = calculate_metrics(y_train_smote, y_pred_train)
    test_metrics = calculate_metrics(y_test, y_pred_test)
    
    print_results("Scenario 3 - RF + PSO (HP + FS)", train_metrics, test_metrics, y_test, y_pred_test, cv_results)
    
    plot_confusion_matrix(y_test, y_pred_test,
                         'Confusion Matrix - RF + PSO (HP + FS)',
                         'cm_scenario3_rf_pso.png')
    
    # Simpan model
    final_model.selected_features = selected_features
    final_model.scaler = data['scaler']
    final_model.imputer = data['imputer']
    final_model.best_hyperparameters = best_params
    
    model_path = os.path.join(MODEL_DIR, 'model_scenario3_rf_pso.pkl')
    dump(final_model, model_path)
    print(f"Model saved: {model_path}")
    
    return train_metrics, test_metrics, cv_results, final_model

# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n" + "#"*90)
    print("# TRAINING - WATER QUALITY CLASSIFICATION")
    print("#"*90)
    
    results = {}
    
    # ========== SCENARIO 1 ==========
    try:
        print("\n" + ">"*90)
        print("> SCENARIO 1: BASELINE RF")
        print(">"*90)
        
        train1, test1, cv1, model1 = train_scenario1_baseline_rf()
        results['scenario1'] = {'train': train1, 'test': test1, 'cv': cv1, 'model': model1}
        
    except Exception as e:
        print(f"\n[ERROR Scenario 1] {e}")
        import traceback
        traceback.print_exc()
    
    # ========== SCENARIO 2 ==========
    try:
        print("\n" + ">"*90)
        print("> SCENARIO 2: RF + PSO (HP Only)")
        print(">"*90)
        
        train2, test2, cv2, model2 = train_scenario2_rf_pso_hp_only()
        results['scenario2'] = {'train': train2, 'test': test2, 'cv': cv2, 'model': model2}
        
    except Exception as e:
        print(f"\n[ERROR Scenario 2] {e}")
        import traceback
        traceback.print_exc()
    
    # ========== SCENARIO 3 ==========
    try:
        print("\n" + ">"*90)
        print("> SCENARIO 3: RF + PSO (HP + Feature Selection)")
        print(">"*90)
        
        train3, test3, cv3, model3 = train_scenario3_rf_pso()
        results['scenario3'] = {'train': train3, 'test': test3, 'cv': cv3, 'model': model3}
        
    except Exception as e:
        print(f"\n[ERROR Scenario 3] {e}")
        import traceback
        traceback.print_exc()
    
    # ========== SUMMARY TABLE ==========
    print("\n" + "#"*90)
    print("#  TRAINING SELESAI - SUMMARY COMPARISON")
    print("#"*90)
    
    if len(results) >= 1:
        print("\n" + "="*130)
        print(f"{'SCENARIO':<25} {'Accuracy (Train)':<22} {'Accuracy (Test)':<22} {'Precision':<22} {'Recall':<22} {'F1-Score (Test)':<22}")
        print("="*130)
        
        # Scenario 1
        if 'scenario1' in results:
            s1 = results['scenario1']
            acc_train = f"{s1['train']['accuracy']*100:.2f}%"
            acc_test = f"{s1['test']['accuracy']*100:.2f}%"
            precision = f"{s1['test']['precision']*100:.2f}%"
            recall = f"{s1['test']['recall']*100:.2f}%"
            f1 = f"{s1['test']['f1_score']*100:.2f}%"
            print(f"{'Baseline RF':<25} {acc_train:<22} {acc_test:<22} {precision:<22} {recall:<22} {f1:<22}")
        
        # Scenario 2
        if 'scenario2' in results:
            s2 = results['scenario2']
            acc_train = f"{s2['train']['accuracy']*100:.2f}%"
            acc_test = f"{s2['test']['accuracy']*100:.2f}%"
            precision = f"{s2['test']['precision']*100:.2f}%"
            recall = f"{s2['test']['recall']*100:.2f}%"
            f1 = f"{s2['test']['f1_score']*100:.2f}%"
            print(f"{'RF+PSO (HP Only)':<25} {acc_train:<22} {acc_test:<22} {precision:<22} {recall:<22} {f1:<22}")
        
        # Scenario 3
        if 'scenario3' in results:
            s3 = results['scenario3']
            acc_train = f"{s3['train']['accuracy']*100:.2f}%"
            acc_test = f"{s3['test']['accuracy']*100:.2f}%"
            precision = f"{s3['test']['precision']*100:.2f}%"
            recall = f"{s3['test']['recall']*100:.2f}%"
            f1 = f"{s3['test']['f1_score']*100:.2f}%"
            print(f"{'RF+PSO (HP+FS)':<25} {acc_train:<22} {acc_test:<22} {precision:<22} {recall:<22} {f1:<22}")
        
        print("="*130)
    
    print(f"\n Training selesai!")
    print(f" Models saved in: {MODEL_DIR}/")
    print(f" Results saved in: {RESULT_DIR}/")
    print("="*90 + "\n")
    
    return results

if __name__ == '__main__':
    main()
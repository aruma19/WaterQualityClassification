# train_modelling_OPTIMIZED_V2.py

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') # Backend non-GUI
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import dump, load
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report)
from sklearn.model_selection import StratifiedKFold, train_test_split
from pyswarms.single.global_best import GlobalBestPSO
from pyswarms.utils.plotters import plot_cost_history
from imblearn.over_sampling import SMOTE

# =============================================================================
# KONFIGURASI GLOBAL
# =============================================================================
CONFIG = {
    'data_path': 'data/processed_improved/data_improved_24param.pkl',
    'result_dir': 'result/scenarios',
    'model_dir': 'model/scenarios',
    'random_state': 42, # untuk memastikan proses acak (data split, bootstrap sampling, smote)  menghasilkan output yang konsisten
    'n_jobs': -1, # Menggunakan semua CPU core
    'pso': {
        'n_particles': 20, # Jumlah partikel
        'iters': 30,       # Jumlah iterasi pencarian
        'options': {'c1': 2.0, 'c2': 2.0, 'w': 0.9} #angka ini untuk mengalikan vektor kecepatan.
    }
}

os.makedirs(CONFIG['result_dir'], exist_ok=True)
os.makedirs(CONFIG['model_dir'], exist_ok=True)

# =============================================================================
# UTILITIES
# =============================================================================

def calculate_metrics(y_true, y_pred):
    """Menghitung metrik performa"""
    return {
        'accuracy': accuracy_score(y_true, y_pred), # proporsi prediksi benar keseluruhan
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0), # seberapa tepat prediksi kelas tertentu
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0), # seberapa banyak kelas tertentu berhasil terdeteksi
        'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0) # keseimbangan presisi dan recall
    }

def save_confusion_matrix(y_true, y_pred, title, filename):
    """Menyimpan plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['Ringan', 'Sedang', 'Berat'],
                yticklabels=['Ringan', 'Sedang', 'Berat'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG['result_dir'], filename), dpi=300)
    plt.close()

# validasi silang untuk cek kestabilan model
def cv_fitness_score(X, y, params, n_splits=5):
    """
    Menghitung fitness berbasis Stratified K-Fold CV untuk PSO.
    SMOTE diterapkan hanya pada fold train agar fold validasi tetap data original,
    sehingga kondisi CV konsisten dengan proses training final.
    """
    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=CONFIG['random_state']
    )

    scores = []

    for train_idx, val_idx in skf.split(X, y):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # SMOTE hanya pada fold train, fold validasi tetap data original
        smote = SMOTE(random_state=CONFIG['random_state'], k_neighbors=5, sampling_strategy='not majority')
        X_tr_smote, y_tr_smote = smote.fit_resample(X_tr, y_tr)

        clf = RandomForestClassifier(**params)
        clf.fit(X_tr_smote, y_tr_smote)

        y_pred = clf.predict(X_val)
        acc = accuracy_score(y_val, y_pred)
        scores.append(acc)

    return np.mean(scores), np.std(scores)

def save_feature_importance(model, features_used, scenario_name):
    """Menyimpan plot feature importance"""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]  # Urutkan dari terbesar

    # Plot
    plt.figure(figsize=(10, 6))
    plt.title(f'Feature Importance - {scenario_name}')
    plt.bar(range(len(features_used)), importances[indices], color='steelblue')
    plt.xticks(range(len(features_used)), [features_used[i] for i in indices], rotation=90)
    plt.xlabel('Features')
    plt.ylabel('Importance')
    plt.tight_layout()
    
    filename = f'feature_importance_{scenario_name.lower().replace(" ", "_")}.png'
    plt.savefig(os.path.join(CONFIG['result_dir'], filename), dpi=300)
    plt.close()
   
def print_model_params(model, scenario_name):
    """Menampilkan parameter Random Forest yang digunakan"""
    print("\n" + "="*60)
    print(f"PARAMETER MODEL - {scenario_name}")
    print("="*60)

    params = model.get_params()

    important_params = [
        "n_estimators",
        "criterion",
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
        "max_features",
        "bootstrap",
        "random_state"
    ]

    for p in important_params:
        print(f"{p:<20}: {params[p]}")

# =============================================================================
# CORE TRAINING ENGINE
# =============================================================================

def finalize_run(scenario_name, model_params, data_dict, selected_features=None, use_smote=True):
    """
    Eksekusi Final: Train, Evaluate (Train & Test), Save.
    """
    print(f"\n{'='*60}")
    print(f"RUNNING: {scenario_name}")
    print(f"{'='*60}")

    # 1. Prepare Data
    if use_smote:
        X_train = data_dict['X_train']           # data SMOTE
        y_train = data_dict['y_train']
        print("-> Menggunakan data SMOTE untuk training.")
    else:
        X_train = data_dict['X_train_original']  # data original (non-SMOTE)
        y_train = data_dict['y_train_original']
        print("-> Menggunakan data ORIGINAL (tanpa SMOTE) untuk training.")
    X_test = data_dict['X_test']
    y_test = data_dict['y_test']
    
    # Filter fitur jika ada seleksi fitur (Scenario 3)
    features_used = data_dict['features']
    if selected_features is not None:
        X_train = X_train[selected_features]
        X_test = X_test[selected_features]
        features_used = selected_features
        print(f"-> Feature Selection: Menggunakan {len(features_used)} fitur.")

    # 3. Final Training (pada data SMOTE/Processed)
    model = RandomForestClassifier(**model_params, n_jobs=CONFIG['n_jobs'])
    model.fit(X_train, y_train)
    
    # CETAK PARAMETER YANG DIPAKAI
    print_model_params(model, scenario_name)
    
    # 4. Prediction (Train & Test)
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # 5. Metrics Calculation
    train_metrics = calculate_metrics(y_train, y_pred_train)
    test_metrics = calculate_metrics(y_test, y_pred_test)
    
    # 5b. CV Evaluation pada data original untuk cek generalisasi dan deteksi overfitting
    X_train_orig = data_dict['X_train_original']
    y_train_orig = data_dict['y_train_original']
    if selected_features is not None:
        X_train_orig = X_train_orig[selected_features]
    cv_params = {k: v for k, v in model_params.items() if k != 'n_jobs'}
    cv_mean, cv_std = cv_fitness_score(X_train_orig, y_train_orig, cv_params, n_splits=5)

    # 6. Reporting to Terminal
    print(f"\n[HASIL EVALUASI]")
    print(f"  TRAIN Accuracy : {train_metrics['accuracy']*100:.2f}%")
    print(f"  TEST  Accuracy : {test_metrics['accuracy']*100:.2f}%")
    print(f"  Precision : {test_metrics['precision']*100:.2f}%")
    print(f"  Recall    : {test_metrics['recall']*100:.2f}%")
    print(f"  TEST  F1-Score : {test_metrics['f1_score']*100:.2f}%")
    print(f"  CV Accuracy    : {cv_mean*100:.2f}% | {cv_std*100:.2f}% (std rendah = model stabil & tidak overfit)")
    
    print(f"\n[CLASSIFICATION REPORT - DATA TEST]")
    print(classification_report(y_test, y_pred_test, target_names=['Ringan', 'Sedang', 'Berat'], zero_division=0))
    
    # 7. Saving Artifacts
    # Plot CM
    save_confusion_matrix(y_test, y_pred_test, f'CM - {scenario_name}', f'cm_{scenario_name.lower().replace(" ", "_")}.png')
    
    # Plot Feature Importance
    save_feature_importance(model, features_used, scenario_name)
    
    # Save Model
    model.selected_features = features_used
    model.scaler = data_dict['scaler']
    model.imputer = data_dict['imputer']
    model.best_params = model_params
    
    filename = f'model_{scenario_name.lower().replace(" ", "_")}.pkl'
    dump(model, os.path.join(CONFIG['model_dir'], filename))
    print(f"-> Model saved: {filename}")
    
    # Return dictionary lengkap untuk summary
    return {
        'scenario': scenario_name,
        'train_metrics': train_metrics,
        'test_metrics': test_metrics,
        'cv_mean': cv_mean,      # untuk summary tabel
        'cv_std': cv_std         # untuk summary tabel
    }

# =============================================================================
# PSO OBJECTIVE & RUNNER
# =============================================================================

def get_pso_objective(X, y, feature_names=None):
    """
    Objective function untuk PSO (Hyperparameter & Feature Selection)
    PERBAIKAN:
    - Fitness sekarang menggunakan Stratified K-Fold CV Mean
    - Lebih robust dibanding hanya 1 kali train-test split
    """

    def objective_function(particles):
        costs = []

        for p in particles:
            # Dibulatkan ke Integer. Decode Hyperparameters (4 dimensi pertama)
            n_est = int(np.clip(p[0], 50, 200))
            max_d = int(np.clip(p[1], 5, 20))
            min_ss = int(np.clip(p[2], 2, 20))
            min_sl = int(np.clip(p[3], 1, 10))

            params = {
                'n_estimators': n_est,
                'max_depth': max_d,
                'min_samples_split': min_ss,
                'min_samples_leaf': min_sl,
                'random_state': CONFIG['random_state'],
                'n_jobs': CONFIG['n_jobs']
            }

            # Decode Features (dimensi ke-5 dst)
            current_X = X
            penalty = 0

            # MAPPING SELEKSI FITUR (Dimensi 5 ke atas)
            # Mengubah nilai kontinu menjadi biner (0/1) untuk seleksi fitur
            if feature_names is not None:
                mask = (p[4:] > 0.5).astype(int)  # Threshold 0.5 pers 2.8

                if np.sum(mask) == 0:  # Cegah 0 fitur
                    costs.append(1.0)
                    continue

                # Pilih fitur yang mask nya = 1
                selected_cols = [
                    feature_names[i]
                    for i, m in enumerate(mask)
                    if m == 1
                ]

                current_X = X[selected_cols]

                # Sedikit penalti agar memilih fitur lebih sedikit jika akurasi sama
                penalty = 0.002 * (len(selected_cols) / len(feature_names))

            # ===============================
            # PERBAIKAN UTAMA:
            # Fitness PSO dihitung dengan CV Mean
            # ===============================
            cv_mean, _ = cv_fitness_score(current_X, y, params, n_splits=5)

            # Rumus Fitness
            costs.append((1.0 - cv_mean) + penalty)
            # costs.append((1.0 - acc) + penalty)

        return np.array(costs)

    return objective_function

def run_pso(data_dict, mode='hp_only'):
    """Menjalankan optimasi PSO"""
    print(f"\n--- Starting PSO Optimization ({mode}) ---")

    X_train_raw = data_dict['X_train_original']  # ← Gunakan data original (non-SMOTE) agar fold validasi tidak terkontaminasi data sintetis
    y_train_raw = data_dict['y_train_original']
    feat_names = data_dict['features']

    # Setup Dimensi
    dim_hp = 4
    min_b = [50, 5, 2, 1]       # Batas bawah
    max_b = [200, 20, 20, 10]   # Batas atas

    # Mode HP+FS: tambah dimensi fitur
    features_arg = None
    if mode == 'hp_fs':
        n_feats = len(feat_names)  # 24
        dimensions = dim_hp + n_feats
        min_b += [0.0] * n_feats
        max_b += [1.0] * n_feats
        features_arg = feat_names
    else:
        dimensions = dim_hp

    bounds = (np.array(min_b), np.array(max_b))

    # Inisialisasi PSO
    optimizer = GlobalBestPSO(
        n_particles=CONFIG['pso']['n_particles'],
        dimensions=dimensions,
        options=CONFIG['pso']['options'],
        bounds=bounds
    )

    # Run optimization
    cost, pos = optimizer.optimize(
        get_pso_objective(X_train_raw, y_train_raw, features_arg),
        iters=CONFIG['pso']['iters']
    )
    
    plot_cost_history(optimizer.cost_history)
    plt.title(f'Konvergensi PSO - {mode.upper()}')
    plt.xlabel('Iterasi')
    plt.ylabel('Best Cost (1 - CV Accuracy)')
    plt.tight_layout()

    filename_conv = f'pso_convergence_{mode}.png'
    plt.savefig(os.path.join(CONFIG['result_dir'], filename_conv), dpi=300)
    plt.close()
    print(f"-> Convergence plot saved: {filename_conv}")

    # Decode Best Result
    best_params = {
        'n_estimators': int(pos[0]),
        'max_depth': int(pos[1]),
        'min_samples_split': int(pos[2]),
        'min_samples_leaf': int(pos[3]),
        'random_state': CONFIG['random_state']
    }

    selected_feats = None
    if mode == 'hp_fs':
        mask = (pos[4:] > 0.5).astype(int)
        selected_feats = [
            feat_names[i]
            for i, m in enumerate(mask)
            if m == 1
        ]
        if not selected_feats:
            selected_feats = feat_names

    return best_params, selected_feats


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    print("Loading Data...")
    try:
        data = load(CONFIG['data_path'])
    except FileNotFoundError:
        print(f"Error: File {CONFIG['data_path']} tidak ditemukan.")
        return

    results = []

    # --- SCENARIO 1: BASELINE ---
    params_base = {'random_state': 42}
    results.append(finalize_run("Scenario 1 - Baseline", params_base, data, use_smote=True))

    # --- SCENARIO 2: PSO (Hyperparameter) ---
    best_hp, _ = run_pso(data, mode='hp_only')
    results.append(finalize_run("Scenario 2 - PSO HP", best_hp, data))

    # --- SCENARIO 3: PSO (HP + Feature Selection) ---
    best_hp_fs, best_feats = run_pso(data, mode='hp_fs')
    results.append(finalize_run("Scenario 3 - PSO HP+FS", best_hp_fs, data, selected_features=best_feats))

    # --- SUMMARY TABLE ---
    print("\n" + "#"*100)
    print("FINAL SUMMARY COMPARISON")
    print("#"*100)
    # Header Tabel
    print(f"{'Scenario':<25} | {'Acc Train':<10} | {'Acc Test':<10} | {'F1 Test':<10} | {'CV Acc | Std':<20}")
    print("-" * 85)
    
    for r in results:
        train_acc = r['train_metrics']['accuracy']
        test_acc = r['test_metrics']['accuracy']
        f1_test = r['test_metrics']['f1_score']
        cv_mean = r['cv_mean']
        cv_std = r['cv_std']
        
        print(f"{r['scenario']:<25} | {train_acc*100:.2f}%    | {test_acc*100:.2f}%    | {f1_test*100:.2f}% | {cv_mean*100:.2f}% | {cv_std*100:.2f}%")

    print("#"*100 + "\n")

if __name__ == '__main__':
    main()
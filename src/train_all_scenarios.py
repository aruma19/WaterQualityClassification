# src/train_all_scenarios.py
# Training dan evaluasi 4 skenario pemodelan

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
from sklearn.model_selection import train_test_split
from pyswarms.single.global_best import GlobalBestPSO

# Konfigurasi
RESULT_DIR = 'result/scenarios'
MODEL_DIR = 'model/scenarios'
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def calculate_metrics(y_true, y_pred, y_train_true, y_train_pred):
    """Hitung semua metrik evaluasi"""
    metrics = {
        'accuracy_test': accuracy_score(y_true, y_pred),
        'accuracy_train': accuracy_score(y_train_true, y_train_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        'overfitting_gap': accuracy_score(y_train_true, y_train_pred) - accuracy_score(y_true, y_pred)
    }
    return metrics

def plot_confusion_matrix(y_true, y_pred, title, filename):
    """Plot dan simpan confusion matrix"""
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

def print_evaluation_report(scenario_name, metrics, y_test, y_pred):
    """Print laporan evaluasi lengkap"""
    print(f"\n{'='*70}")
    print(f"HASIL EVALUASI: {scenario_name}")
    print(f"{'='*70}")
    print(f"Akurasi Train    : {metrics['accuracy_train']*100:.2f}%")
    print(f"Akurasi Test     : {metrics['accuracy_test']*100:.2f}%")
    print(f"Precision        : {metrics['precision']*100:.2f}%")
    print(f"Recall           : {metrics['recall']*100:.2f}%")
    print(f"F1-Score         : {metrics['f1_score']*100:.2f}%")
    print(f"\nOverfitting Gap  : {metrics['overfitting_gap']*100:.2f}%")
    
    if metrics['overfitting_gap'] > 0.10:
        print(f"STATUS           : ⚠️  OVERFITTING TERDETEKSI")
    elif metrics['overfitting_gap'] < 0.05:
        print(f"STATUS           :  GOOD FIT (Excellent)")
    else:
        print(f"STATUS           :  ACCEPTABLE FIT")
    
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, 
                                target_names=['Ringan', 'Sedang', 'Berat'],
                                zero_division=0))
    print(f"{'='*70}\n")

# =============================================================================
# SCENARIO 1: BASELINE JURNAL (24 Parameter - Replika Preprocessing Jurnal)
# =============================================================================

def train_scenario1_baseline_jurnal():
    """
    SKENARIO 1: Baseline Replikasi Jurnal EXACT
    - Dataset: 24 parameter (17-24 fitur setelah feature selection)
    - Preprocessing: Metode jurnal (hapus missing, no imputasi, no scaling, no SMOTE)
    - Model: Random Forest dengan max_depth=15 (sesuai jurnal)
    - Cross-validation: Stratified K-Fold (k=10) - sesuai jurnal
    - Tujuan: Memvalidasi adanya overfitting
    """
    print("\n" + "="*70)
    print("SCENARIO 1: BASELINE JURNAL EXACT REPLICATION (24 Param)")
    print("Referensi: Andika Ristianto (2025) - Jurnal SIMKOM")
    print("="*70)
    
    # Load data
    data_path = 'data/processed_jurnal/data_jurnal_24param.pkl'
    data = load(data_path)
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    print(f"Data loaded: Train={len(X_train)}, Test={len(X_test)}")
    print(f"Features: {len(data['features'])}")
    print(f"Preprocessing: {data['preprocessing_method']}")
    print(f"Split ratio: {data.get('split_ratio', '67:33')}")
    
    # Model RF sesuai jurnal: max_depth=15
    print(f"\n[JURNAL METHOD] Model Configuration:")
    print(f"  Algorithm: Random Forest Classifier")
    print(f"  max_depth: 15 (sesuai jurnal)")
    print(f"  Cross-validation: Stratified K-Fold (k=10)")
    
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    
    model = RandomForestClassifier(
        max_depth=15,  # SESUAI JURNAL
        random_state=42,
        n_jobs=-1
    )
    
    # Cross-validation seperti di jurnal
    print("\n[JURNAL METHOD] Running 10-Fold Cross Validation...")
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    
    # Evaluasi dengan CV (seperti jurnal)
    cv_scores_train = []
    cv_scores_test = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        X_fold_train = X_train.iloc[train_idx]
        y_fold_train = y_train.iloc[train_idx]
        X_fold_val = X_train.iloc[val_idx]
        y_fold_val = y_train.iloc[val_idx]
        
        model.fit(X_fold_train, y_fold_train)
        
        acc_train = model.score(X_fold_train, y_fold_train)
        acc_val = model.score(X_fold_val, y_fold_val)
        
        cv_scores_train.append(acc_train)
        cv_scores_test.append(acc_val)
        
        print(f"  Fold {fold_idx+1}: Train={acc_train:.4f}, Val={acc_val:.4f}")
    
    avg_train = np.mean(cv_scores_train)
    avg_val = np.mean(cv_scores_test)
    std_val = np.std(cv_scores_test)
    
    print(f"\n[CROSS-VALIDATION RESULTS]")
    print(f"  Average Train Accuracy: {avg_train*100:.2f}%")
    print(f"  Average Validation Accuracy: {avg_val*100:.2f}% (+/- {std_val*100:.2f}%)")
    print(f"  Overfitting Gap (CV): {(avg_train - avg_val)*100:.2f}%")
    
    # Train final model on full training data
    print(f"\n[FINAL MODEL] Training on full training data...")
    model.fit(X_train, y_train)
    
    # Prediksi
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Evaluasi
    metrics = calculate_metrics(y_test, y_pred_test, y_train, y_pred_train)
    
    # Add CV metrics
    metrics['avg_cv_train'] = avg_train
    metrics['avg_cv_val'] = avg_val
    metrics['cv_overfitting_gap'] = avg_train - avg_val
    
    print_evaluation_report("Scenario 1 - Baseline Jurnal (EXACT)", metrics, y_test, y_pred_test)
    
    print(f"\n[COMPARISON WITH JURNAL]")
    print(f"  Jurnal reported - Train: 100%, Test: 91.43% (avg CV)")
    print(f"  Our replication - Train: {metrics['accuracy_train']*100:.2f}%, Test: {metrics['accuracy_test']*100:.2f}%")
    print(f"  CV Validation: {avg_val*100:.2f}% (expected ~91.43%)")
    
    # Confusion Matrix
    plot_confusion_matrix(y_test, y_pred_test, 
                         'Confusion Matrix - Baseline Jurnal (24 Param, max_depth=15)',
                         'cm_scenario1_jurnal.png')
    
    # Simpan model
    model.selected_features = data['features']
    model.cv_scores = {'train': cv_scores_train, 'val': cv_scores_test}
    dump(model, os.path.join(MODEL_DIR, 'model_scenario1_jurnal.pkl'))
    
    return metrics, model

# =============================================================================
# SCENARIO 2: BASELINE IMPROVED (24 Parameter - Preprocessing Improved, RF Default)
# =============================================================================

def train_scenario2_improved_rf():
    """
    SKENARIO 2: Baseline Improved Preprocessing
    - Dataset: 24 parameter
    - Preprocessing: Improved (median, outlier handling, SMOTE)
    - Model: Random Forest default (tanpa PSO)
    - Tujuan: Evaluasi kontribusi preprocessing improved
    """
    print("\n" + "="*70)
    print("SCENARIO 2: BASELINE IMPROVED PREPROCESSING (24 Param - RF Only)")
    print("="*70)
    
    data_path = 'data/processed_improved/data_improved_24param_rf.pkl'
    data = load(data_path)
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    print(f"Data loaded: Train={len(X_train)}, Test={len(X_test)}")
    print(f"Features: {len(data['features'])}")
    print(f"Preprocessing method: {data['preprocessing_method']}")
    print(f"SMOTE applied: {data['imbalance_handled']}")
    
    # Model RF Default
    model = RandomForestClassifier(
        n_estimators=10,
        random_state=42,
        min_samples_split=5,
        min_samples_leaf=5,
        n_jobs=-1,
        class_weight=None
    )
    
    print("Training model...")
    model.fit(X_train, y_train)
    
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    metrics = calculate_metrics(y_test, y_pred_test, y_train, y_pred_train)
    print_evaluation_report("Scenario 2 - Improved Preprocessing (RF)", metrics, y_test, y_pred_test)
    
    plot_confusion_matrix(y_test, y_pred_test,
                         'Confusion Matrix - Improved Preprocessing (24 Param, RF Only)',
                         'cm_scenario2_improved_rf.png')
    
    model.selected_features = data['features']
    dump(model, os.path.join(MODEL_DIR, 'model_scenario2_improved_rf.pkl'))
    
    return metrics, model

# =============================================================================
# SCENARIO 3: MODEL USULAN RF+PSO (24 Parameter - Improved + PSO)
# =============================================================================

def objective_function_pso(particles, X_train, y_train, X_val, y_val):
    costs = []
    for particle in particles:
        n_estimators = int(np.clip(particle[0], 50, 300))
        max_depth = int(np.clip(particle[1], 5, 20))
        min_samples_split = int(np.clip(particle[2], 2, 20))
        min_samples_leaf = int(np.clip(particle[3], 1, 10))
        
        feature_mask = (particle[4:] > 0.5).astype(int)
        
        if np.sum(feature_mask) == 0:
            costs.append(1.0)
            continue
        
        X_train_masked = X_train.iloc[:, feature_mask == 1]
        X_val_masked = X_val.iloc[:, feature_mask == 1]
        
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=42,
            n_jobs=-1,
            class_weight=None
        )
        
        model.fit(X_train_masked, y_train)
        y_pred = model.predict(X_val_masked)
        acc = accuracy_score(y_val, y_pred)
        
        costs.append(1.0 - acc)
    
    return np.array(costs)


def train_scenario3_rf_pso():
    """
    SKENARIO 3: Model Usulan RF + PSO
    - Dataset: 24 parameter
    - Preprocessing: Improved
    - Model: Random Forest + PSO (hyperparameter tuning + feature selection)
    - Tujuan: Solusi optimal mengatasi overfitting
    """
    print("\n" + "="*70)
    print("SCENARIO 3: MODEL USULAN RF + PSO (24 Param)")
    print("="*70)
    
    data_path = 'data/processed_improved/data_improved_24param_pso.pkl'
    data = load(data_path)
    
    X_train_full = data['X_train']
    X_test = data['X_test']
    y_train_full = data['y_train']
    y_test = data['y_test']
    features = data['features']
    n_features = len(features)
    
    print(f"Data loaded: Train={len(X_train_full)}, Test={len(X_test)}")
    print(f"Features: {n_features}")
    
    # Split validation untuk PSO
    X_train_pso, X_val_pso, y_train_pso, y_val_pso = train_test_split(
        X_train_full, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
    )
    
    print(f"PSO validation split: Train={len(X_train_pso)}, Val={len(X_val_pso)}")
    
    # Setup PSO
    dimensions = 4 + n_features
    min_bound = np.array([50, 5, 2, 1] + [0.0] * n_features)
    max_bound = np.array([300, 20, 20, 10] + [1.0] * n_features)
    bounds = (min_bound, max_bound)
    options = {'c1': 0.5, 'c2': 0.3, 'w': 0.9}
    
    print(f"\nMemulai PSO Optimization...")
    print(f"  Particles: 20")
    print(f"  Iterations: 30")
    print(f"  Dimensions: {dimensions} (2 HP + {n_features} features)")
    
    optimizer = GlobalBestPSO(
        n_particles=20,
        dimensions=dimensions,
        options=options,
        bounds=bounds
    )
    
    cost, pos = optimizer.optimize(
        objective_function_pso, iters=30,
        X_train=X_train_pso, y_train=y_train_pso,
        X_val=X_val_pso, y_val=y_val_pso
    )
    
    # Ekstrak hasil terbaik
    best_n_estimators = int(np.clip(pos[0], 50, 300))
    best_max_depth = int(np.clip(pos[1], 5, 30))
    best_min_samples_split = int(np.clip(pos[2], 2, 20))
    best_min_samples_leaf = int(np.clip(pos[3], 1, 10))

    feature_mask = (pos[4:] > 0.5).astype(int)
    selected_features = [features[i] for i, m in enumerate(feature_mask) if m == 1]
    
    if len(selected_features) == 0:
        selected_features = features
    
    print(f"\n PSO Optimization selesai!")
    print(f"  Best n_estimators: {best_n_estimators}")
    print(f"  Best max_depth: {best_max_depth}")
    print(f"  Best min_samples_split: {best_min_samples_split}")
    print(f"  Best min_samples_leaf: {best_min_samples_leaf}")
    print(f"  Selected features: {len(selected_features)}/{n_features}")
    print(f"  Features: {selected_features}")
    
    # Retrain dengan full training data
    X_train_final = X_train_full[selected_features]
    X_test_final = X_test[selected_features]
    
    final_model = RandomForestClassifier(
        n_estimators=best_n_estimators,
        max_depth=best_max_depth,
        min_samples_split=best_min_samples_split,
        min_samples_leaf=best_min_samples_leaf,
        random_state=42,
        n_jobs=-1,
        class_weight=None
    )

    
    print("\nRetraining model dengan parameter optimal...")
    final_model.fit(X_train_final, y_train_full)
    
    y_pred_train = final_model.predict(X_train_final)
    y_pred_test = final_model.predict(X_test_final)
    
    metrics = calculate_metrics(y_test, y_pred_test, y_train_full, y_pred_train)
    print_evaluation_report("Scenario 3 - RF + PSO", metrics, y_test, y_pred_test)
    
    plot_confusion_matrix(y_test, y_pred_test,
                         'Confusion Matrix - RF + PSO (24 Param)',
                         'cm_scenario3_rf_pso.png')
    final_model.selected_features = selected_features 
    final_model.best_hyperparameters = {
        'n_estimators': best_n_estimators,
        'max_depth': best_max_depth,
        'min_samples_split': best_min_samples_split,
        'min_samples_leaf': best_min_samples_leaf
    }
    dump(final_model, os.path.join(MODEL_DIR, 'model_scenario3_rf_pso.pkl'))
    
    return metrics, final_model

# =============================================================================
# SCENARIO 4: BASELINE KOMPARASI (8 Parameter - Improved Preprocessing)
# =============================================================================

def train_scenario4_baseline_8param():
    """
    SKENARIO 4: Baseline Komparasi 8 Parameter
    - Dataset: 8 parameter standar
    - Preprocessing: Improved (median, outlier, SMOTE)
    - Model: Random Forest default
    - Tujuan: Validasi relevansi dataset 8 parameter standar
    """
    print("\n" + "="*70)
    print("SCENARIO 4: BASELINE KOMPARASI (8 Param Standar)")
    print("="*70)
    
    data_path = 'data/processed_improved/data_improved_8param_baseline.pkl'
    data = load(data_path)
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    print(f"Data loaded: Train={len(X_train)}, Test={len(X_test)}")
    print(f"Features: {len(data['features'])}")
    print(f"Standard parameters: {data['features']}")
    
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight=None
    )
    
    print("Training model...")
    model.fit(X_train, y_train)
    
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    metrics = calculate_metrics(y_test, y_pred_test, y_train, y_pred_train)
    print_evaluation_report("Scenario 4 - Baseline 8 Param", metrics, y_test, y_pred_test)
    
    plot_confusion_matrix(y_test, y_pred_test,
                         'Confusion Matrix - Baseline 8 Param (Improved)',
                         'cm_scenario4_baseline_8param.png')
    
    model.selected_features = data['features']
    dump(model, os.path.join(MODEL_DIR, 'model_scenario4_baseline_8param.pkl'))
    
    return metrics, model

# =============================================================================
# MAIN EXECUTION & COMPARISON
# =============================================================================

def create_comparison_table(all_metrics):
    """Buat tabel perbandingan hasil semua skenario"""
    df = pd.DataFrame(all_metrics).T
    df = df.round(4)
    
    print("\n" + "="*90)
    print("TABEL PERBANDINGAN HASIL SEMUA SKENARIO")
    print("="*90)
    print(df.to_string())
    print("="*90)
    
    # Simpan ke CSV
    df.to_csv(os.path.join(RESULT_DIR, 'comparison_table.csv'))
    print(f"\n Tabel perbandingan disimpan di: {RESULT_DIR}/comparison_table.csv")
    
    # Visualisasi perbandingan
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    scenarios = list(all_metrics.keys())
    
    # Plot 1: Akurasi Train vs Test
    ax1 = axes[0, 0]
    x = np.arange(len(scenarios))
    width = 0.35
    ax1.bar(x - width/2, [all_metrics[s]['accuracy_train'] for s in scenarios], 
            width, label='Train', color='skyblue')
    ax1.bar(x + width/2, [all_metrics[s]['accuracy_test'] for s in scenarios], 
            width, label='Test', color='coral')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Train vs Test Accuracy')
    ax1.set_xticks(x)
    ax1.set_xticklabels(['S1:Jurnal', 'S2:Improved', 'S3:PSO', 'S4:8Param'], rotation=45)
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    
    # Plot 2: Overfitting Gap
    ax2 = axes[0, 1]
    gaps = [all_metrics[s]['overfitting_gap'] for s in scenarios]
    colors = ['red' if g > 0.10 else 'orange' if g > 0.05 else 'green' for g in gaps]
    ax2.bar(scenarios, gaps, color=colors, alpha=0.7)
    ax2.axhline(y=0.10, color='r', linestyle='--', label='Overfitting Threshold')
    ax2.axhline(y=0.05, color='orange', linestyle='--', label='Acceptable')
    ax2.set_ylabel('Overfitting Gap')
    ax2.set_title('Overfitting Analysis')
    ax2.set_xticklabels(['S1', 'S2', 'S3', 'S4'])
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    # Plot 3: F1-Score
    ax3 = axes[1, 0]
    f1_scores = [all_metrics[s]['f1_score'] for s in scenarios]
    ax3.bar(scenarios, f1_scores, color='mediumseagreen', alpha=0.7)
    ax3.set_ylabel('F1-Score')
    ax3.set_title('F1-Score Comparison')
    ax3.set_xticklabels(['S1', 'S2', 'S3', 'S4'])
    ax3.grid(axis='y', alpha=0.3)
    
    # Plot 4: Precision & Recall
    ax4 = axes[1, 1]
    precision = [all_metrics[s]['precision'] for s in scenarios]
    recall = [all_metrics[s]['recall'] for s in scenarios]
    x = np.arange(len(scenarios))
    ax4.bar(x - width/2, precision, width, label='Precision', color='lightblue')
    ax4.bar(x + width/2, recall, width, label='Recall', color='lightcoral')
    ax4.set_ylabel('Score')
    ax4.set_title('Precision vs Recall')
    ax4.set_xticks(x)
    ax4.set_xticklabels(['S1', 'S2', 'S3', 'S4'])
    ax4.legend()
    ax4.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, 'comparison_visualization.png'), dpi=300)
    plt.close()
    print(f" Visualisasi perbandingan disimpan di: {RESULT_DIR}/comparison_visualization.png")

def main():
    """Main execution - Train semua skenario dan buat perbandingan"""
    print("\n" + "#"*90)
    print("# TRAINING ALL SCENARIOS - WATER QUALITY CLASSIFICATION")
    print("#"*90)
    
    all_metrics = {}
    
    # Scenario 1
    try:
        metrics1, model1 = train_scenario1_baseline_jurnal()
        all_metrics['Scenario 1: Jurnal'] = metrics1
    except Exception as e:
        print(f"[ERROR] Scenario 1 gagal: {e}")
    
    # Scenario 2
    try:
        metrics2, model2 = train_scenario2_improved_rf()
        all_metrics['Scenario 2: Improved RF'] = metrics2
    except Exception as e:
        print(f"[ERROR] Scenario 2 gagal: {e}")
    
    # Scenario 3
    try:
        metrics3, model3 = train_scenario3_rf_pso()
        all_metrics['Scenario 3: RF+PSO'] = metrics3
    except Exception as e:
        print(f"[ERROR] Scenario 3 gagal: {e}")
    
    # Scenario 4
    try:
        metrics4, model4 = train_scenario4_baseline_8param()
        all_metrics['Scenario 4: 8 Param'] = metrics4
    except Exception as e:
        print(f"[ERROR] Scenario 4 gagal: {e}")
    
    # Comparison
    if len(all_metrics) > 0:
        create_comparison_table(all_metrics)
    
    print("\n" + "#"*90)
    print("# SEMUA SKENARIO SELESAI!")
    print("#"*90)

if __name__ == '__main__':
    main()
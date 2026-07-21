# analyze_smote_impact.py
# Program untuk menganalisis dampak SMOTE terhadap performa model baseline

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import load
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report)
from sklearn.model_selection import StratifiedKFold
from imblearn.over_sampling import SMOTE

# =============================================================================
# KONFIGURASI
# =============================================================================
CONFIG = {
    'data_path': 'data/processed_improved/data_improved_24param.pkl',
    'result_dir': 'result/smote_analysis',
    'random_state': 42,
    'n_jobs': -1
}

os.makedirs(CONFIG['result_dir'], exist_ok=True)

# =============================================================================
# UTILITIES
# =============================================================================

def calculate_metrics(y_true, y_pred):
    """Menghitung metrik performa"""
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0)
    }

def cv_fitness_score(X, y, params, n_splits=5, use_smote=True):
    """
    Menghitung fitness berbasis Stratified K-Fold CV.
    Parameter use_smote menentukan apakah SMOTE diterapkan pada fold train.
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

        # Apply SMOTE jika diminta
        if use_smote:
            smote = SMOTE(random_state=CONFIG['random_state'], k_neighbors=5, sampling_strategy='not majority')
            X_tr, y_tr = smote.fit_resample(X_tr, y_tr)

        clf = RandomForestClassifier(**params)
        clf.fit(X_tr, y_tr)

        y_pred = clf.predict(X_val)
        acc = accuracy_score(y_val, y_pred)
        scores.append(acc)

    return np.mean(scores), np.std(scores)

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

def analyze_class_distribution(y_train, y_train_smote, y_test):
    """Menganalisis distribusi kelas sebelum dan sesudah SMOTE"""
    print("\n" + "="*60)
    print("ANALISIS DISTRIBUSI KELAS")
    print("="*60)
    
    # Train Original
    train_dist = pd.Series(y_train).value_counts().sort_index()
    print("\nTRAIN (Original - Tanpa SMOTE):")
    for cls, count in train_dist.items():
        pct = (count / len(y_train)) * 100
        print(f"  Kelas {cls}: {count:4d} ({pct:5.2f}%)")
    print(f"  Total: {len(y_train)}")
    
    # Train SMOTE
    train_smote_dist = pd.Series(y_train_smote).value_counts().sort_index()
    print("\nTRAIN (Setelah SMOTE):")
    for cls, count in train_smote_dist.items():
        pct = (count / len(y_train_smote)) * 100
        print(f"  Kelas {cls}: {count:4d} ({pct:5.2f}%)")
    print(f"  Total: {len(y_train_smote)}")
    
    # Test
    test_dist = pd.Series(y_test).value_counts().sort_index()
    print("\nTEST (Tidak berubah):")
    for cls, count in test_dist.items():
        pct = (count / len(y_test)) * 100
        print(f"  Kelas {cls}: {count:4d} ({pct:5.2f}%)")
    print(f"  Total: {len(y_test)}")
    
    # Visualisasi
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Train Original
    axes[0].bar(train_dist.index, train_dist.values, color='steelblue', alpha=0.7)
    axes[0].set_title('Train (Original - Tanpa SMOTE)')
    axes[0].set_xlabel('Kelas')
    axes[0].set_ylabel('Jumlah Sample')
    axes[0].set_xticks([0, 1, 2])
    axes[0].set_xticklabels(['Ringan', 'Sedang', 'Berat'])
    for i, v in enumerate(train_dist.values):
        axes[0].text(i, v + 5, str(v), ha='center', fontweight='bold')
    
    # Train SMOTE
    axes[1].bar(train_smote_dist.index, train_smote_dist.values, color='coral', alpha=0.7)
    axes[1].set_title('Train (Setelah SMOTE)')
    axes[1].set_xlabel('Kelas')
    axes[1].set_ylabel('Jumlah Sample')
    axes[1].set_xticks([0, 1, 2])
    axes[1].set_xticklabels(['Ringan', 'Sedang', 'Berat'])
    for i, v in enumerate(train_smote_dist.values):
        axes[1].text(i, v + 5, str(v), ha='center', fontweight='bold')
    
    # Test
    axes[2].bar(test_dist.index, test_dist.values, color='lightgreen', alpha=0.7)
    axes[2].set_title('Test (Tidak Berubah)')
    axes[2].set_xlabel('Kelas')
    axes[2].set_ylabel('Jumlah Sample')
    axes[2].set_xticks([0, 1, 2])
    axes[2].set_xticklabels(['Ringan', 'Sedang', 'Berat'])
    for i, v in enumerate(test_dist.values):
        axes[2].text(i, v + 5, str(v), ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG['result_dir'], 'class_distribution.png'), dpi=300)
    plt.close()
    print(f"\n-> Visualisasi distribusi kelas disimpan: class_distribution.png")

def run_baseline_analysis(data_dict, use_smote=True):
    """
    Menjalankan analisis baseline dengan atau tanpa SMOTE.
    TIDAK MENYIMPAN MODEL - hanya untuk analisis.
    """
    scenario_name = "Baseline WITH SMOTE" if use_smote else "Baseline WITHOUT SMOTE"
    print(f"\n{'='*60}")
    print(f"RUNNING: {scenario_name}")
    print(f"{'='*60}")

    # Prepare Data
    if use_smote:
        X_train = data_dict['X_train']
        y_train = data_dict['y_train']
        print("-> Menggunakan data SMOTE untuk training.")
    else:
        X_train = data_dict['X_train_original']
        y_train = data_dict['y_train_original']
        print("-> Menggunakan data ORIGINAL (tanpa SMOTE) untuk training.")
    
    X_test = data_dict['X_test']
    y_test = data_dict['y_test']

    # Model Parameters (Baseline - default sklearn)
    model_params = {
        'random_state': CONFIG['random_state'],
        'n_jobs': CONFIG['n_jobs']
    }

    # Training
    print("\n-> Training model...")
    model = RandomForestClassifier(**model_params)
    model.fit(X_train, y_train)
    
    # Print parameters
    print("\nPARAMETER MODEL (Default):")
    important_params = ["n_estimators", "max_depth", "min_samples_split", 
                       "min_samples_leaf", "max_features", "bootstrap"]
    for p in important_params:
        print(f"  {p:<20}: {model.get_params()[p]}")

    # Prediction
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Metrics
    train_metrics = calculate_metrics(y_train, y_pred_train)
    test_metrics = calculate_metrics(y_test, y_pred_test)
    
    # Cross-Validation pada data original
    X_train_orig = data_dict['X_train_original']
    y_train_orig = data_dict['y_train_original']
    cv_params = {'random_state': CONFIG['random_state'], 'n_jobs': CONFIG['n_jobs']}
    
    # CV dengan SMOTE jika scenario menggunakan SMOTE
    cv_mean, cv_std = cv_fitness_score(X_train_orig, y_train_orig, cv_params, 
                                       n_splits=5, use_smote=use_smote)

    # Reporting
    print(f"\n{'='*60}")
    print(f"HASIL EVALUASI - {scenario_name}")
    print(f"{'='*60}")
    print(f"\nMETRIK PERFORMA:")
    print(f"  TRAIN Accuracy : {train_metrics['accuracy']*100:.2f}%")
    print(f"  TEST  Accuracy : {test_metrics['accuracy']*100:.2f}%")
    print(f"  TEST  Precision: {test_metrics['precision']*100:.2f}%")
    print(f"  TEST  Recall   : {test_metrics['recall']*100:.2f}%")
    print(f"  TEST  F1-Score : {test_metrics['f1_score']*100:.2f}%")
    print(f"\nVALIDASI SILANG (5-Fold CV):")
    print(f"  CV Accuracy    : {cv_mean*100:.2f}% ± {cv_std*100:.2f}%")
    print(f"  (Std rendah = model stabil & tidak overfit)")
    
    # Classification Report per kelas
    print(f"\nCLASSIFICATION REPORT (TEST DATA):")
    print(classification_report(y_test, y_pred_test, 
                               target_names=['Ringan', 'Sedang', 'Berat'], 
                               zero_division=0))
    
    # Confusion Matrix
    cm_filename = f'cm_baseline_{"with_smote" if use_smote else "without_smote"}.png'
    save_confusion_matrix(y_test, y_pred_test, 
                         f'Confusion Matrix - {scenario_name}', 
                         cm_filename)
    print(f"-> Confusion Matrix disimpan: {cm_filename}")
    
    return {
        'scenario': scenario_name,
        'train_metrics': train_metrics,
        'test_metrics': test_metrics,
        'cv_mean': cv_mean,
        'cv_std': cv_std,
        'train_size': len(y_train),
        'test_size': len(y_test)
    }

def create_comparison_visualizations(results):
    """Membuat visualisasi perbandingan"""
    
    # Extract data
    scenarios = [r['scenario'] for r in results]
    test_acc = [r['test_metrics']['accuracy'] * 100 for r in results]
    test_f1 = [r['test_metrics']['f1_score'] * 100 for r in results]
    test_prec = [r['test_metrics']['precision'] * 100 for r in results]
    test_rec = [r['test_metrics']['recall'] * 100 for r in results]
    cv_acc = [r['cv_mean'] * 100 for r in results]
    
    # Create comparison plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Test Accuracy
    axes[0, 0].bar(range(len(scenarios)), test_acc, color=['steelblue', 'coral'], alpha=0.7)
    axes[0, 0].set_title('Test Accuracy Comparison', fontweight='bold', fontsize=12)
    axes[0, 0].set_ylabel('Accuracy (%)')
    axes[0, 0].set_xticks(range(len(scenarios)))
    axes[0, 0].set_xticklabels(['Without SMOTE', 'With SMOTE'], rotation=15, ha='right')
    axes[0, 0].set_ylim([0, 100])
    axes[0, 0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(test_acc):
        axes[0, 0].text(i, v + 1, f'{v:.2f}%', ha='center', fontweight='bold')
    
    # 2. F1-Score
    axes[0, 1].bar(range(len(scenarios)), test_f1, color=['steelblue', 'coral'], alpha=0.7)
    axes[0, 1].set_title('Test F1-Score Comparison', fontweight='bold', fontsize=12)
    axes[0, 1].set_ylabel('F1-Score (%)')
    axes[0, 1].set_xticks(range(len(scenarios)))
    axes[0, 1].set_xticklabels(['Without SMOTE', 'With SMOTE'], rotation=15, ha='right')
    axes[0, 1].set_ylim([0, 100])
    axes[0, 1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(test_f1):
        axes[0, 1].text(i, v + 1, f'{v:.2f}%', ha='center', fontweight='bold')
    
    # 3. Precision & Recall
    x = np.arange(len(scenarios))
    width = 0.35
    axes[1, 0].bar(x - width/2, test_prec, width, label='Precision', color='lightblue', alpha=0.7)
    axes[1, 0].bar(x + width/2, test_rec, width, label='Recall', color='lightcoral', alpha=0.7)
    axes[1, 0].set_title('Precision & Recall Comparison', fontweight='bold', fontsize=12)
    axes[1, 0].set_ylabel('Score (%)')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(['Without SMOTE', 'With SMOTE'], rotation=15, ha='right')
    axes[1, 0].set_ylim([0, 100])
    axes[1, 0].legend()
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    # 4. CV Accuracy
    cv_std = [r['cv_std'] * 100 for r in results]
    axes[1, 1].bar(range(len(scenarios)), cv_acc, color=['steelblue', 'coral'], alpha=0.7, 
                   yerr=cv_std, capsize=10)
    axes[1, 1].set_title('Cross-Validation Accuracy (5-Fold)', fontweight='bold', fontsize=12)
    axes[1, 1].set_ylabel('CV Accuracy (%)')
    axes[1, 1].set_xticks(range(len(scenarios)))
    axes[1, 1].set_xticklabels(['Without SMOTE', 'With SMOTE'], rotation=15, ha='right')
    axes[1, 1].set_ylim([0, 100])
    axes[1, 1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(cv_acc):
        axes[1, 1].text(i, v + 2, f'{v:.2f}%\n±{cv_std[i]:.2f}%', ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG['result_dir'], 'smote_comparison.png'), dpi=300)
    plt.close()
    print("\n-> Visualisasi perbandingan disimpan: smote_comparison.png")

# =============================================================================
# MAIN
# =============================================================================

def main():
    print("="*80)
    print(" ANALISIS DAMPAK SMOTE TERHADAP PERFORMA MODEL BASELINE")
    print("="*80)
    
    print("\nLoading Data...")
    try:
        data = load(CONFIG['data_path'])
    except FileNotFoundError:
        print(f"Error: File {CONFIG['data_path']} tidak ditemukan.")
        return

    # Analisis distribusi kelas
    analyze_class_distribution(data['y_train_original'], data['y_train'], data['y_test'])

    results = []

    # Scenario 1: Baseline WITHOUT SMOTE
    results.append(run_baseline_analysis(data, use_smote=False))

    # Scenario 2: Baseline WITH SMOTE
    results.append(run_baseline_analysis(data, use_smote=True))

    # Summary Comparison
    print("\n" + "#"*100)
    print("SUMMARY COMPARISON: SMOTE vs NON-SMOTE")
    print("#"*100)
    print(f"\n{'Scenario':<25} | {'Train Size':<11} | {'Acc Train':<10} | {'Acc Test':<10} | {'F1 Test':<10} | {'CV Acc ± Std':<20}")
    print("-" * 105)
    
    for r in results:
        train_acc = r['train_metrics']['accuracy']
        test_acc = r['test_metrics']['accuracy']
        f1_test = r['test_metrics']['f1_score']
        cv_mean = r['cv_mean']
        cv_std = r['cv_std']
        train_size = r['train_size']
        
        print(f"{r['scenario']:<25} | {train_size:<11} | {train_acc*100:>6.2f}%    | {test_acc*100:>6.2f}%    | {f1_test*100:>6.2f}%    | {cv_mean*100:>6.2f}% ± {cv_std*100:.2f}%")
    
    # Calculate improvement
    if len(results) == 2:
        acc_diff = (results[1]['test_metrics']['accuracy'] - results[0]['test_metrics']['accuracy']) * 100
        f1_diff = (results[1]['test_metrics']['f1_score'] - results[0]['test_metrics']['f1_score']) * 100
        
        print("\n" + "="*105)
        print("DAMPAK SMOTE:")
        print(f"  Peningkatan Test Accuracy : {acc_diff:+.2f}%")
        print(f"  Peningkatan F1-Score      : {f1_diff:+.2f}%")
        
        if acc_diff > 0:
            print(f"\n   SMOTE memberikan PENINGKATAN performa sebesar {acc_diff:.2f}%")
        elif acc_diff < 0:
            print(f"\n   SMOTE MENURUNKAN performa sebesar {abs(acc_diff):.2f}%")
        else:
            print(f"\n  - SMOTE tidak memberikan dampak signifikan")
    
    print("#"*100 + "\n")
    
    # Create visualizations
    create_comparison_visualizations(results)
    
    print(f"\nSemua hasil analisis disimpan di: {CONFIG['result_dir']}/")
    print("File yang dihasilkan:")
    print("  1. class_distribution.png    - Distribusi kelas sebelum/sesudah SMOTE")
    print("  2. smote_comparison.png       - Perbandingan metrik performa")
    print("  3. cm_baseline_without_smote.png - Confusion matrix tanpa SMOTE")
    print("  4. cm_baseline_with_smote.png    - Confusion matrix dengan SMOTE")

if __name__ == '__main__':
    main()
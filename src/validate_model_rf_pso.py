# validate_scenario3_nested_cv.py
# VALIDASI TAMBAHAN: Nested Cross-Validation untuk Scenario 3

import numpy as np
import pandas as pd
from joblib import load
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

def nested_cross_validation(X, y, selected_features, best_params, n_outer=5, n_inner=5):
    """
    Nested Cross-Validation:
    - Outer loop: Evaluasi performa model
    - Inner loop: Tidak perlu (karena hyperparameter sudah ditentukan PSO)
    
    Fungsi ini untuk VALIDASI apakah performa 100% konsisten di split berbeda
    """
    print("\n" + "="*80)
    print("NESTED CROSS-VALIDATION - VALIDASI SCENARIO 3")
    print("="*80)
    
    outer_cv = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=42)
    
    outer_scores = []
    fold_results = []
    
    print(f"\nMenjalankan {n_outer}-Fold Cross-Validation dengan hyperparameter optimal...")
    print(f"Fitur terpilih: {len(selected_features)}/{len(X.columns)}")
    
    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), 1):
        # Split data
        X_train_fold = X.iloc[train_idx][selected_features]
        X_test_fold = X.iloc[test_idx][selected_features]
        y_train_fold = y.iloc[train_idx]
        y_test_fold = y.iloc[test_idx]
        
        # Training dengan hyperparameter optimal
        model = RandomForestClassifier(**best_params)
        model.fit(X_train_fold, y_train_fold)
        
        # Prediksi
        y_pred = model.predict(X_test_fold)
        
        # Metrik
        acc = accuracy_score(y_test_fold, y_pred)
        f1 = f1_score(y_test_fold, y_pred, average='weighted')
        cm = confusion_matrix(y_test_fold, y_pred)
        
        outer_scores.append(acc)
        fold_results.append({
            'fold': fold_idx,
            'accuracy': acc,
            'f1_score': f1,
            'confusion_matrix': cm,
            'n_train': len(y_train_fold),
            'n_test': len(y_test_fold)
        })
        
        print(f"  Fold {fold_idx}: Accuracy={acc*100:.2f}%, F1={f1*100:.2f}% | Train={len(y_train_fold)}, Test={len(y_test_fold)}")
    
    # Summary
    mean_acc = np.mean(outer_scores)
    std_acc = np.std(outer_scores)
    
    print(f"\n{'='*80}")
    print(f"HASIL NESTED CV:")
    print(f"  Mean Accuracy: {mean_acc*100:.2f}% ± {std_acc*100:.2f}%")
    print(f"  Min Accuracy:  {np.min(outer_scores)*100:.2f}%")
    print(f"  Max Accuracy:  {np.max(outer_scores)*100:.2f}%")
    print(f"{'='*80}\n")
    
    return {
        'mean_accuracy': mean_acc,
        'std_accuracy': std_acc,
        'all_scores': outer_scores,
        'fold_details': fold_results
    }

def multiple_random_splits(X, y, selected_features, best_params, n_splits=10):
    """
    Test model dengan MULTIPLE RANDOM SPLITS berbeda
    Untuk memvalidasi apakah performa konsisten di berbagai random_state
    """
    print("\n" + "="*80)
    print("MULTIPLE RANDOM SPLITS VALIDATION")
    print("="*80)
    
    from sklearn.model_selection import train_test_split
    
    scores = []
    
    print(f"\nMenjalankan {n_splits} kali random split (80:20)...")
    
    for i in range(n_splits):
        X_train, X_test, y_train, y_test = train_test_split(
            X[selected_features], y, 
            test_size=0.2, 
            random_state=i,  # BERBEDA setiap iterasi
            stratify=y
        )
        
        # Buat copy best_params untuk menghindari modifikasi
        model_params = best_params.copy()
        model = RandomForestClassifier(**model_params)
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        scores.append(acc)
        
        print(f"  Split {i+1}: Accuracy={acc*100:.2f}%")
    
    mean_acc = np.mean(scores)
    std_acc = np.std(scores)
    
    print(f"\n{'='*80}")
    print(f"HASIL MULTIPLE SPLITS:")
    print(f"  Mean Accuracy: {mean_acc*100:.2f}% ± {std_acc*100:.2f}%")
    print(f"  Min Accuracy:  {np.min(scores)*100:.2f}%")
    print(f"  Max Accuracy:  {np.max(scores)*100:.2f}%")
    print(f"{'='*80}\n")
    
    return {
        'mean_accuracy': mean_acc,
        'std_accuracy': std_acc,
        'all_scores': scores
    }

def main():
    print("\n" + "#"*80)
    print("# VALIDASI TAMBAHAN - SCENARIO 3")
    print("# Memastikan akurasi 100% bukan karena kebetulan random split")
    print("#"*80)
    
    # Load data
    print("\nLoading data...")
    data = load('data/processed_improved/data_improved_24param.pkl')
    
    X_train_original = data['X_train_original']
    y_train_original = data['y_train_original']
    
    # Load model scenario 3
    print("Loading model scenario 3...")
    model = load('model/scenarios/model_scenario3_rf_pso.pkl')
    
    selected_features = model.selected_features
    best_params = model.best_hyperparameters
    
    print(f"\nModel Info:")
    print(f"  Selected Features: {len(selected_features)}/24")
    print(f"  Hyperparameters: {best_params}")
    
    # === VALIDASI 1: Nested CV ===
    cv_results = nested_cross_validation(
        X_train_original, y_train_original, 
        selected_features, best_params
    )
    
    # === VALIDASI 2: Multiple Random Splits ===
    split_results = multiple_random_splits(
        X_train_original, y_train_original,
        selected_features, best_params
    )
    
    # === INTERPRETASI ===
    print("\n" + "#"*80)
    print("# INTERPRETASI HASIL")
    print("#"*80)
    
    cv_mean = cv_results['mean_accuracy']
    cv_std = cv_results['std_accuracy']
    split_mean = split_results['mean_accuracy']
    split_std = split_results['std_accuracy']
    
    print(f"\n1. Nested CV: {cv_mean*100:.2f}% ± {cv_std*100:.2f}%")
    print(f"2. Multiple Splits: {split_mean*100:.2f}% ± {split_std*100:.2f}%")
    
    # Criteria untuk validasi
    is_valid = True
    issues = []
    
    if cv_std > 0.05:  # Std > 5%
        issues.append(f"  CV std tinggi ({cv_std*100:.2f}%) → model tidak stabil")
        is_valid = False
    
    if split_std > 0.05:
        issues.append(f"  Split std tinggi ({split_std*100:.2f}%) → sensitif terhadap random split")
        is_valid = False
    
    if cv_mean < 0.95:  # < 95%
        issues.append(f"  CV mean rendah ({cv_mean*100:.2f}%) → performa inkonsisten")
        is_valid = False
    
    print(f"\n{'='*80}")
    if is_valid:
        print(" HASIL VALID: Model konsisten dan robust")
        print("   Akurasi 100% di test set kemungkinan BUKAN kebetulan")
    else:
        print(" HASIL PERLU PERHATIAN:")
        for issue in issues:
            print(f"   {issue}")
        print("\n   Rekomendasi:")
        print("   - Akurasi 100% mungkin karena kebetulan random split (random_state=42)")
        print("   - Gunakan hasil CV mean sebagai estimasi performa yang lebih realistis")
        print("   - Pertimbangkan untuk mengumpulkan data tambahan")
    print(f"{'='*80}\n")
    
    return cv_results, split_results

if __name__ == '__main__':
    main()
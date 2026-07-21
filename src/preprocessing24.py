# src/preprocessing_improved.py

import os
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
from joblib import dump

OUTPUT_DIR = 'data/processed_improved'
os.makedirs(OUTPUT_DIR, exist_ok=True)
    
# =========================================================
# MAIN PREPROCESSING FUNCTION
# =========================================================
def preprocess_improved_method(file_path: str, output_label: str, use_smote=True):
    """
    Preprocessing IMPROVED (FINAL - Best Practice Skripsi):

    1. Baca CSV
    2. Hapus Duplikat, Deteksi missing value
    3. Label encoding
    4. Drop kolom non-fitur
    5. Split train/test (80:20)

    --- FIT DI TRAIN ONLY ---

    6. Imputasi MEDIAN (fit di train, transform ke train & test)
    7. MinMax Scaling (fit di train, transform ke train & test)
    8. SMOTE (hanya TRAIN)
    """

    print(f"\n{'='*60}")
    print(f"PREPROCESSING IMPROVED METHOD (FINAL): {output_label}")
    print(f"File: {file_path}")
    print(f"{'='*60}")

    # 1. Baca CSV
    df = pd.read_csv(file_path)
    if len(df.columns) == 1 and ';' in df.columns[0]:
        df = pd.read_csv(file_path, sep=';')

    print(f"Data: {df.shape[0]} rows, {df.shape[1]} columns")

    # 2. Hapus duplikat
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        print(f"Menghapus {dup_count} baris duplikat")
        df = df.drop_duplicates()
    
    # 3. Deteksi Missing Values (sebelum split - hanya untuk info)
    print("\n[DATA CLEANSING] Deteksi Missing Values")
    missing_count = df.isna().sum()
    total_missing = missing_count.sum()

    print(f"Total missing values (SELURUH DATASET): {total_missing}")

    if total_missing > 0:
        print("Kolom dengan missing values:")
        for col in missing_count[missing_count > 0].index:
            print(f"  - {col}: {missing_count[col]}")
    else:
        print("Tidak ditemukan missing values.")

    # 4. Label Encoding
    status_col = "Status Mutu Air"
    status_mapping = {'ringan': 0, 'sedang': 1, 'berat': 2}
    df['StatusMutu_Encoded'] = df[status_col].map(status_mapping)

    if df['StatusMutu_Encoded'].isna().any():
        raise ValueError("Terdapat label status mutu yang belum ter-mapping.")

    print(f"Distribusi kelas AWAL: {df['StatusMutu_Encoded'].value_counts().to_dict()}")

    # 5. Pisahkan fitur dan label
    X = df.drop(
        [status_col, 'StatusMutu_Encoded', 'No', 'Nama Sungai',
         'Lokasi/Koordinat', 'Periode/Tanggal'],
        axis=1,
        errors='ignore'
    )
    y = df['StatusMutu_Encoded']
    feature_names = X.columns.tolist()

    # =====================================================
    # SPLIT DULU SEBELUM PREPROCESSING!
    # =====================================================
    print("\n[SPLIT] Train-Test Split (80:20)")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)} samples")
    print(f"Test: {len(X_test)} samples")

    # =====================================================
    # SIMPAN DATA ORIGINAL (SEBELUM PREPROCESSING)
    # Ini yang penting untuk pencarian kelas sebenarnya!
    # =====================================================
    X_train_original = X_train.copy()
    X_test_original = X_test.copy()
    y_train_original = y_train.copy()
    y_test_original = y_test.copy()
    
    print("\n[INFO] Data original disimpan untuk pencarian kelas sebenarnya")

    # =====================================================
    # 6. IMPUTASI MEDIAN (FIT DI TRAIN)
    # =====================================================
    print("\n[IMPUTASI] Median - FIT di TRAIN, TRANSFORM ke TRAIN & TEST")
    
    imputer = SimpleImputer(strategy='median')
    
    # Fit di TRAIN
    X_train_imputed = imputer.fit_transform(X_train)
    
    # Transform ke TEST (pakai parameter dari TRAIN)
    X_test_imputed = imputer.transform(X_test)
    
    X_train_imputed = pd.DataFrame(X_train_imputed, columns=feature_names)
    X_test_imputed = pd.DataFrame(X_test_imputed, columns=feature_names)
    
    imputer_path = os.path.join(OUTPUT_DIR, f'imputer_{output_label}.pkl')
    dump(imputer, imputer_path)   
    print(f" Imputasi selesai (fit di train, transform ke test): {imputer_path}")

    # =====================================================
    # 7. SCALING (FIT DI TRAIN)
    # =====================================================
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_test_scaled = scaler.transform(X_test_imputed)
    
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_names)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_names)
    
    scaler_path = os.path.join(OUTPUT_DIR, f'scaler_{output_label}.pkl')
    dump(scaler, scaler_path)
    print(f" Scaling selesai | Scaler saved: {scaler_path}")
    
    # =====================================================
    # 8. SMOTE (TRAIN ONLY - TIDAK UNTUK TEST!)
    # =====================================================
    if use_smote:
        print("\n[SMOTE] Oversampling - HANYA di TRAIN")
        print(f"Sebelum SMOTE: {y_train.value_counts().to_dict()}")

        smote = SMOTE(random_state=42, k_neighbors=5, sampling_strategy='not majority')
        X_train_final, y_train_final = smote.fit_resample(X_train_scaled, y_train)

        print(f"Setelah SMOTE: {pd.Series(y_train_final).value_counts().to_dict()}")
        
    else:
        X_train_final = X_train_scaled
        y_train_final = y_train

    # =====================================================
    # SAVE - TAMBAHKAN DATA ORIGINAL!
    # =====================================================
    result = {
        'X_train': X_train_final.reset_index(drop=True),
        'X_test': X_test_scaled.reset_index(drop=True),
        'y_train': y_train_final.reset_index(drop=True),
        'y_test': y_test.reset_index(drop=True),
        
        # TAMBAHAN: DATA ORIGINAL (SEBELUM PREPROCESSING)
        'X_train_original': X_train_original.reset_index(drop=True),
        'X_test_original': X_test_original.reset_index(drop=True),
        'y_train_original': y_train_original.reset_index(drop=True),
        'y_test_original': y_test_original.reset_index(drop=True),
        
        'features': feature_names,
        'preprocessing_method': 'IMPROVED_ANTI_LEAKAGE',
        'imbalance_handled': use_smote,
        'imputer': imputer,
        'scaler': scaler
    }

    output_path = os.path.join(OUTPUT_DIR, f'data_{output_label}.pkl')
    dump(result, output_path)

    print(f" Data disimpan di: {output_path}")
    print(f"   - Data setelah preprocessing: X_train, X_test, y_train, y_test")
    print(f"   - Data original: X_train_original, X_test_original, y_train_original, y_test_original")
    print(f"{'='*60}\n")

    return result

if __name__ == '__main__':
    # Nama File untuk dimasukkan ke modlling
    EKSPERIMENTAL_FILE = 'data/KualitasAirDLH.csv'
    
    print("\n" + "="*70)
    print("PREPROCESSING IMPROVED - MULTIPLE SCENARIOS")
    print("="*70)
    
    # Skenario 1 dan 2: 24 param
    try:
        print("\n[SKENARIO 1 dan 2] Dataset 24 Parameter")
        preprocess_improved_method(EKSPERIMENTAL_FILE, 'improved_24param', use_smote=False)
    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*70)
    print("[SUCCESS] Semua preprocessing improved selesai!")
    print("="*70)
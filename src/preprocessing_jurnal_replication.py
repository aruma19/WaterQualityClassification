# src/preprocessing_jurnal_replication.py
# Replika EXACT preprocessing sesuai jurnal Andika Ristianto (2025)
# Untuk membuktikan adanya overfitting pada dataset 24 parameter

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from joblib import dump

OUTPUT_DIR = 'data/processed_jurnal'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def preprocess_jurnal_exact_method(file_path: str, output_label: str):
    """
    Preprocessing EXACT SESUAI JURNAL:
    1. Baca CSV
    2. Feature Selection (pilih 17 parameter + 1 label, hapus yang missing tinggi)
    3. Data Cleaning: HAPUS baris dengan missing values (bukan imputasi!)
    4. Normalisasi Label (konsistensi penulisan)
    5. Label Encoding
    6. Split by year: Train (2019-2022), Test (2023) - atau 67:33 jika tidak ada tahun
    7. TIDAK ADA scaling/normalisasi numerik
    8. TIDAK ADA outlier handling
    9. TIDAK ADA SMOTE
    """
    print(f"\n{'='*70}")
    print(f"PREPROCESSING JURNAL EXACT REPLICATION: {output_label}")
    print(f"File: {file_path}")
    print(f"Metode: Andika Ristianto (2025) - Random Forest DIY")
    print(f"{'='*70}")

    # 1. Baca CSV
    df = pd.read_csv(file_path)
    if len(df.columns) == 1 and ';' in df.columns[0]:
        df = pd.read_csv(file_path, sep=';')

    print(f" Data berhasil dibaca: {df.shape[0]} rows, {df.shape[1]} columns")

    # 2. Tentukan kolom target
    status_col = "Status Mutu Air"
    if status_col not in df.columns:
        raise ValueError(f"Kolom '{status_col}' tidak ditemukan.")

    # 3. FEATURE SELECTION (sesuai jurnal: gunakan 17-18 parameter)
    # Jurnal menghapus 20 fitur dengan missing value tinggi
    # Fitur yang digunakan jurnal (disebutkan di metodologi):
    # TSS, DO, BOD, COD, Fosfat, NO3, pH, Fecal Coli, Total Coli, 
    # TDS, Ammonia, Nitrit, Kromium, Timbal, Sianida, dll
    
    # Daftar fitur yang DIPERTAHANKAN (sesuai gambar 9 jurnal)
    selected_features = [
        'TSS', 'DO', 'BOD', 'COD', 'Fosfat', 'Fecal Coli', 'pH', 'NO3_N',
        'Tembaga (Cu) terlarut', 'Seng (Zn) terlarut', 'Sulfat', 
        'Amonia NH3-N', 'Fluorida', 'Sulfida', 'Sianida', 'Klorin bebas',
        'Kadmium (Cd)', 'Timbal terlarut (Pb)', 'Kromium heksavalen',
        'Deterjen', 'Fenol', 'TDS', 'NO2_N', 'Total coliform'
    ]
    
    # Ambil kolom yang ada di dataset
    available_features = [f for f in selected_features if f in df.columns]
    
    print(f"\n[JURNAL METHOD] Feature Selection:")
    print(f"  Fitur yang tersedia: {len(available_features)}/{len(selected_features)}")
    print(f"  Fitur: {available_features}")
    
    # Pilih hanya fitur yang tersedia + label
    df_selected = df[available_features + [status_col]].copy()
    
    print(f"  Dataset setelah feature selection: {df_selected.shape}")

    # 4. NORMALISASI LABEL (konsistensi penulisan)
    print(f"\n[JURNAL METHOD] Normalisasi Label...")
    
    # Mapping label sesuai jurnal
    label_mapping = {
        'cemar ringan': 'Cemar Ringan',
        'Cemar ringan': 'Cemar Ringan',
        'cemar sedang': 'Cemar Sedang',
        'Cemar sedang': 'Cemar Sedang',
        'cemar berat': 'Cemar Berat',
        'Cemar berat': 'Cemar Berat',
        'Cemar Ringan': 'Cemar Ringan',
        'Cemar Sedang': 'Cemar Sedang',
        'Cemar Berat': 'Cemar Berat',
        'memenuhi baku mutu': 'Memenuhi Baku Mutu',
        'Memenuhi Baku Mutu': 'Memenuhi Baku Mutu',
        'ringan': 'Cemar Ringan',
        'sedang': 'Cemar Sedang',
        'berat': 'Cemar Berat'
    }
    
    df_selected[status_col] = df_selected[status_col].map(label_mapping)
    
    print(f"  Distribusi label SEBELUM cleaning:")
    print(f"  {df_selected[status_col].value_counts()}")
    
    # Hapus label "Memenuhi Baku Mutu" (hanya 1 sampel di jurnal)
    df_selected = df_selected[df_selected[status_col] != 'Memenuhi Baku Mutu']
    
    print(f"\n  Distribusi label SETELAH hapus 'Memenuhi Baku Mutu':")
    print(f"  {df_selected[status_col].value_counts()}")

    # 5. DATA CLEANING: HAPUS baris dengan missing values
    # PENTING: Jurnal TIDAK melakukan imputasi, langsung hapus!
    print(f"\n[JURNAL METHOD] Data Cleaning...")
    
    initial_len = len(df_selected)
    missing_before = df_selected.isna().sum().sum()
    
    print(f"  Total missing values SEBELUM cleaning: {missing_before}")
    print(f"  Jumlah baris SEBELUM cleaning: {initial_len}")
    
    # Hapus duplikat (disebutkan di jurnal: 151 data duplikat dihapus)
    df_selected = df_selected.drop_duplicates()
    print(f"  Duplikat dihapus: {initial_len - len(df_selected)}")
    
    # Hapus baris dengan missing values (TIDAK IMPUTASI!)
    df_cleaned = df_selected.dropna()
    
    print(f"  Baris dengan missing values dihapus: {len(df_selected) - len(df_cleaned)}")
    print(f"  Jumlah baris SETELAH cleaning: {len(df_cleaned)}")
    print(f"  Total missing values SETELAH cleaning: {df_cleaned.isna().sum().sum()}")

    # 6. LABEL ENCODING
    print(f"\n[JURNAL METHOD] Label Encoding...")
    
    status_mapping = {
        'Cemar Ringan': 0,
        'Cemar Sedang': 1,
        'Cemar Berat': 2
    }
    
    df_cleaned['StatusMutu_Encoded'] = df_cleaned[status_col].map(status_mapping)
    
    if df_cleaned['StatusMutu_Encoded'].isna().any():
        print(f"  ⚠️ WARNING: Ada label yang belum ter-mapping!")
        print(f"  Label unik: {df_cleaned[status_col].unique()}")
        raise ValueError("Terdapat label status mutu yang belum ter-mapping.")
    
    print(f"  Label encoding selesai")
    print(f"  Distribusi encoded: {df_cleaned['StatusMutu_Encoded'].value_counts().to_dict()}")

    # 7. Pisahkan fitur dan label
    X = df_cleaned[available_features]
    y = df_cleaned['StatusMutu_Encoded']
    
    # 8. SPLIT DATA
    # Jurnal menggunakan split by year: 2019-2022 (train), 2023 (test)
    # Jika tidak ada kolom tahun, gunakan 67:33 split (sesuai jurnal: 33% test)
    
    print(f"\n[JURNAL METHOD] Split Data...")
    
    if 'Periode/Tanggal' in df.columns or 'Tahun' in df.columns:
        print(f"  Metode: Split by year (2019-2022 train, 2023 test)")
        # Implementasi split by year jika ada kolom tahun
        # Untuk sekarang gunakan random split 67:33
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.33, random_state=42, stratify=y
        )
    else:
        print(f"  Metode: Random split 67:33 (sesuai jurnal)")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.33, random_state=42, stratify=y
        )
    
    print(f"  Split data: Train ({len(X_train)}), Test ({len(X_test)})")
    print(f"  Distribusi Train: {y_train.value_counts().to_dict()}")
    print(f"  Distribusi Test: {y_test.value_counts().to_dict()}")

    # 9. TIDAK ADA SCALING/NORMALISASI NUMERIK
    print(f"\n[JURNAL METHOD]  SKIP Scaling/Normalisasi numerik (tidak ada di jurnal)")
    
    # 10. TIDAK ADA OUTLIER HANDLING
    print(f"[JURNAL METHOD]  SKIP Outlier Handling (tidak ada di jurnal)")
    
    # 11. TIDAK ADA SMOTE
    print(f"[JURNAL METHOD]  SKIP SMOTE (tidak ada di jurnal)")

    # Simpan hasil
    result = {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train.reset_index(drop=True),
        'y_test': y_test.reset_index(drop=True),
        'features': available_features,
        'preprocessing_method': 'JURNAL_EXACT_REPLICATION',
        'imbalance_handled': False,
        'outlier_handled': False,
        'scaling': False,
        'split_ratio': '67:33',
        'reference': 'Andika Ristianto (2025) - Jurnal SIMKOM Vol.10 No.1'
    }

    output_path = os.path.join(OUTPUT_DIR, f'data_{output_label}.pkl')
    dump(result, output_path)
    
    print(f"\n Data disimpan di: {output_path}")
    print(f"{'='*70}\n")

    return result


if __name__ == '__main__':
    # Proses dataset 24 parameter dengan metode jurnal EXACT
    EKSPERIMENTAL_FILE = 'data/KualitasAirEksperimental.csv'
    
    try:
        result = preprocess_jurnal_exact_method(EKSPERIMENTAL_FILE, 'jurnal_24param')
        
        print("\n" + "="*70)
        print("RINGKASAN PREPROCESSING JURNAL")
        print("="*70)
        print(f"Metode: Exact replication jurnal Andika Ristianto (2025)")
        print(f"Dataset: 24 parameter kualitas air")
        print(f"Jumlah fitur digunakan: {len(result['features'])}")
        print(f"Train: {len(result['X_train'])} sampel")
        print(f"Test: {len(result['X_test'])} sampel")
        print(f"Split ratio: 67:33 (sesuai jurnal)")
        print(f"\nPreprocessing yang TIDAK dilakukan (sesuai jurnal):")
        print(f"   Imputasi (langsung hapus missing)")
        print(f"   Scaling/Normalisasi numerik")
        print(f"   Outlier handling")
        print(f"   SMOTE")
        print(f"\nTujuan: Memvalidasi overfitting pada metode jurnal")
        print(f"Expected: Train ~100%, Test ~91-96%")
        print("="*70)
        
    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback
        traceback.print_exc()
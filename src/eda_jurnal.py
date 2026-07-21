# src/eda_for_jurnal_replication.py
# EDA khusus untuk memahami kondisi data sebelum replika preprocessing jurnal

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

OUTPUT_DIR = 'result/eda_jurnal'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def analyze_for_jurnal_replication(file_path):
    """EDA untuk memahami kondisi data Anda vs kondisi data jurnal"""
    print("\n" + "="*80)
    print("EDA: ANALISIS DATA UNTUK REPLIKA JURNAL")
    print("="*80)
    
    df = pd.read_csv(file_path)
    if len(df.columns) == 1 and ';' in df.columns[0]:
        df = pd.read_csv(file_path, sep=';')
    
    print(f"\n[BASIC INFO]")
    print(f"Total rows: {len(df)}")
    print(f"Total columns: {len(df.columns)}")
    
    # Ekstrak tahun dari kolom Periode/Tanggal
    if 'Periode/Tanggal' in df.columns:
        df['Tahun'] = pd.to_datetime(df['Periode/Tanggal'], errors='coerce').dt.year
        print(f"\n[TEMPORAL ANALYSIS]")
        print(f"Distribusi data per tahun:")
        print(df['Tahun'].value_counts().sort_index())
        
        unique_years = df['Tahun'].dropna().unique()
        print(f"\nTahun tersedia: {sorted(unique_years)}")
        print(f"Rentang waktu: {len(unique_years)} tahun")
        
        # Bandingkan dengan jurnal
        print(f"\n[COMPARISON WITH JURNAL]")
        print(f"JURNAL: 2019-2023 (5 tahun, 851 data)")
        print(f"  Split: 2019-2022 (train) vs 2023 (test)")
        print(f"YOUR DATA: {min(unique_years):.0f}-{max(unique_years):.0f} ({len(unique_years)} tahun, {len(df)} data)")
        
        if len(unique_years) < 3:
            print(f"   WARNING: Data hanya {len(unique_years)} tahun!")
            print(f"   Tidak bisa temporal split seperti jurnal")
            print(f"   SOLUSI: Gunakan random split 67:33")
    
    # Status Mutu Air
    status_col = "Status Mutu Air"
    if status_col in df.columns:
        print(f"\n[CLASS DISTRIBUTION]")
        print(df[status_col].value_counts())
        
        # Visualisasi
        plt.figure(figsize=(10, 5))
        df[status_col].value_counts().plot(kind='bar', color='skyblue')
        plt.title('Distribusi Status Mutu Air')
        plt.xlabel('Status')
        plt.ylabel('Jumlah')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'class_distribution.png'))
        plt.close()
    
    # Missing values
    print(f"\n[MISSING VALUES ANALYSIS]")
    missing = df.isna().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Column': missing.index,
        'Missing_Count': missing.values,
        'Missing_Percentage': missing_pct.values
    })
    missing_df = missing_df[missing_df['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False)
    
    if len(missing_df) > 0:
        print(f"\nParameter dengan missing values:")
        print(missing_df.to_string(index=False))
        
        # Visualisasi top 20 missing
        if len(missing_df) > 0:
            top_missing = missing_df.head(20)
            plt.figure(figsize=(12, 6))
            plt.barh(top_missing['Column'], top_missing['Missing_Percentage'])
            plt.xlabel('Missing Percentage (%)')
            plt.title('Top 20 Parameters dengan Missing Values')
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, 'missing_values.png'))
            plt.close()
    
    # Feature availability check
    print(f"\n[FEATURE AVAILABILITY CHECK]")
    jurnal_features = [
        'TSS', 'DO', 'BOD', 'COD', 'Fosfat', 'Fecal Coli', 'pH', 'NO3_N',
        'Tembaga (Cu) terlarut', 'Seng (Zn) terlarut', 'Sulfat', 
        'Amonia NH3-N', 'Fluorida', 'Sulfida', 'Sianida', 'Klorin bebas',
        'Kadmium (Cd)', 'Timbal terlarut (Pb)', 'Kromium heksavalen',
        'Deterjen', 'Fenol', 'TDS', 'NO2_N', 'Total coliform'
    ]
    
    available = [f for f in jurnal_features if f in df.columns]
    not_available = [f for f in jurnal_features if f not in df.columns]
    
    print(f"Parameter JURNAL yang TERSEDIA: {len(available)}/{len(jurnal_features)}")
    print(f"   Available: {available}")
    if not_available:
        print(f"   Not available: {not_available}")
    
    # Rekomendasi
    print(f"\n[REKOMENDASI UNTUK REPLIKA]")
    print(f"1. Feature Selection:")
    print(f"   - Gunakan {len(available)} parameter yang tersedia")
    print(f"   - Catat di skripsi: '{len(not_available)} parameter jurnal tidak tersedia'")
    print(f"\n2. Data Split:")
    if 'Tahun' in df.columns and len(df['Tahun'].dropna().unique()) >= 3:
        print(f"   - Bisa temporal split (by year)")
    else:
        print(f"   - Gunakan random split 67:33 (sesuai proporsi jurnal)")
    print(f"\n3. Missing Values:")
    if len(missing_df) > 0:
        high_missing = missing_df[missing_df['Missing_Percentage'] > 30]
        print(f"   - {len(high_missing)} parameter dengan >30% missing")
        print(f"   - Akan terhapus banyak data saat dropna()")
        print(f"   - Estimated data remaining: ~{len(df) - len(df[df.isna().any(axis=1)])} rows")
    
    print(f"\n" + "="*80)
    print(f"EDA selesai! Output disimpan di: {OUTPUT_DIR}/")
    print(f"="*80)

if __name__ == '__main__':
    EKSPERIMENTAL_FILE = 'data/KualitasAirEksperimental.csv'
    
    try:
        analyze_for_jurnal_replication(EKSPERIMENTAL_FILE)
    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback
        traceback.print_exc()
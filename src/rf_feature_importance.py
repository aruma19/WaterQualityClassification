# =============================================================
# feature_importance_tambahan.py
# Jalankan SETELAH train_modelling_CORRECT.py selesai
# Tambahkan feature importance ke semua skenario
# =============================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from joblib import load
import os

RESULT_DIR = 'result/scenarios'
os.makedirs(RESULT_DIR, exist_ok=True)

# =============================================================
# FUNGSI UTAMA: Ambil + Plot Feature Importance
# =============================================================
def get_and_plot_importance(model, feature_names, title, filename, top_n=None):
    """
    Ambil feature_importances_ dari Random Forest model
    dan buat horizontal bar chart.
    
    Parameters:
    - model: RandomForestClassifier yang sudah di-fit
    - feature_names: list nama fitur
    - title: judul chart
    - filename: nama file output
    - top_n: kalau ada, hanya tampilkan top N fitur (None = tampilkan semua)
    """
    # Ambil importance dari model
    importances = model.feature_importances_
    
    # Buat DataFrame untuk sorting
    imp_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=True)  # ascending untuk barh
    
    # Kalau ada top_n filter
    if top_n is not None and top_n < len(imp_df):
        imp_df = imp_df.tail(top_n)  # tail karena ascending
    
    # Print ke console
    print(f"\n[{title}]")
    print(f"{'Fitur':<35} {'Importance':>12}")
    print("-" * 48)
    for _, row in imp_df.sort_values('importance', ascending=False).iterrows():
        bar = "|" * int(row['importance'] * 100)
        print(f"  {row['feature']:<33} {row['importance']:>10.4f}  {bar}")
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, max(6, len(imp_df) * 0.4)))
    
    colors = ['#1E8449' if imp > imp_df['importance'].median() else '#A9CCE3' 
              for imp in imp_df['importance']]
    
    bars = ax.barh(imp_df['feature'], imp_df['importance'], color=colors, edgecolor='white', height=0.7)
    
    # Label nilai di ujung bar
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.003, bar.get_y() + bar.get_height()/2,
                f'{width:.4f}', ha='left', va='center', fontsize=9, color='#2C3E50')
    
    ax.set_xlabel('Feature Importance (Gini)', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_xlim(0, imp_df['importance'].max() * 1.15)
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(RESULT_DIR, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Plot saved: {save_path}")
    
    return imp_df


def plot_comparison_selected_vs_all(imp_scenario1, imp_scenario2, selected_features):
    """
    Plot perbandingan: 
    - Scenario 1 (24 fitur, importance semua)
    - Scenario 2 (hanya 4 fitur yang terpilih PSO, importance dari model Scenario 2)
    
    Ini untuk menjelaskan di presentasi: 
    "PSO memilih fitur yang memang punya importance tinggi"
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # --- Kiri: Scenario 1 semua fitur (highlight yang terpilih) ---
    s1_sorted = imp_scenario1.sort_values('importance', ascending=True)
    colors_left = ['#E74C3C' if f in selected_features else '#AED6F1' 
                   for f in s1_sorted['feature']]
    
    axes[0].barh(s1_sorted['feature'], s1_sorted['importance'], 
                 color=colors_left, edgecolor='white', height=0.7)
    axes[0].set_title('Skenario 1: Baseline RF (24 Fitur)\n = Dipilih PSO', 
                      fontsize=11, fontweight='bold')
    axes[0].set_xlabel('Importance (Gini)')
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)
    axes[0].grid(axis='x', alpha=0.3)
    
    # --- Kanan: Scenario 2 hanya 4 fitur terpilih ---
    s2_sorted = imp_scenario2.sort_values('importance', ascending=True)
    
    axes[1].barh(s2_sorted['feature'], s2_sorted['importance'], 
                 color='#E74C3C', edgecolor='white', height=0.5)
    axes[1].set_title('Skenario 2: RF+PSO (4 Fitur Terpilih)\nImportance dari model teroptimasi', 
                      fontsize=11, fontweight='bold')
    axes[1].set_xlabel('Importance (Gini)')
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)
    axes[1].grid(axis='x', alpha=0.3)
    
    # Label nilai
    for ax in axes:
        for patch in ax.patches:
            width = patch.get_width()
            ax.text(width + 0.005, patch.get_y() + patch.get_height()/2,
                    f'{width:.3f}', ha='left', va='center', fontsize=9)
    
    plt.suptitle('Justifikasi Seleksi Fitur: PSO vs Baseline', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    save_path = os.path.join(RESULT_DIR, 'comparison_selected_vs_all.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Comparison plot saved: {save_path}")


# =============================================================
# MAIN: Load model dan generate semua plot
# =============================================================
def main():
    print("\n" + "=" * 70)
    print(" FEATURE IMPORTANCE - SEMUA SKENARIO")
    print("=" * 70)
    
    # --- Load Scenario 1 ---
    print("\n[LOADING] Scenario 1: Baseline RF")
    model1 = load('model/scenarios/model_scenario_1_-_baseline.pkl')
    features_s1 = model1.selected_features  # 24 fitur
    
    # --- Load Scenario 2 ---
    print("[LOADING] Scenario 2: RF + PSO (HP + FS)")
    model2 = load('model/scenarios/model_scenario_2_-_pso_hp.pkl')
    features_s2 = model2.selected_features  # 4 fitur (hasil PSO)
    
    # --- Load Scenario 3 ---
    print("[LOADING] Scenario 3: RF + PSO (HP Only)")
    model3 = load('model/scenarios/model_scenario_3_-_pso_hp+fs.pkl')
    features_s3 = model3.selected_features  # 24 fitur
    
    # =====================================================
    # SCENARIO 1: Feature importance semua 24 fitur
    # =====================================================
    print("\n" + "-" * 50)
    print("SCENARIO 1: Baseline RF - 24 Fitur")
    imp_s1 = get_and_plot_importance(
        model1, features_s1,
        title='Feature Importance - Skenario 1: Baseline RF (24 Fitur)',
        filename='importance_scenario1_baseline.png'
    )
    
    # =====================================================
    # SCENARIO 2: Feature importance 4 fitur terpilih
    # =====================================================
    print("\n" + "-" * 50)
    print("SCENARIO 2: RF + PSO - 4 Fitur Terpilih")
    imp_s2 = get_and_plot_importance(
        model2, features_s2,
        title='Feature Importance - Skenario 2: RF+PSO (4 Fitur Terpilih)',
        filename='importance_scenario2_pso_fs.png'
    )
    
    # =====================================================
    # SCENARIO 3: Feature importance semua 24 fitur (HP optimized)
    # =====================================================
    print("\n" + "-" * 50)
    print("SCENARIO 3: RF + PSO HP Only - 24 Fitur")
    imp_s3 = get_and_plot_importance(
        model3, features_s3,
        title='Feature Importance - Skenario 3: RF+PSO HP Only (24 Fitur)',
        filename='importance_scenario3_pso_hp.png'
    )
    
    # =====================================================
    # COMPARISON: Justifikasi seleksi fitur PSO
    # =====================================================
    print("\n" + "-" * 50)
    print("COMPARISON: Selected vs All Features")
    plot_comparison_selected_vs_all(imp_s1, imp_s2, features_s2)
    
    # =====================================================
    # SUMMARY TABLE
    # =====================================================
    print("\n" + "=" * 70)
    print(" SUMMARY: Fitur yang dipilih PSO vs Importance di Baseline")
    print("=" * 70)
    print(f"\n{'Fitur Terpilih PSO':<35} {'Importance di Baseline (S1)':>20}")
    print("-" * 58)
    
    for feat in features_s2:
        val = imp_s1[imp_s1['feature'] == feat]['importance'].values
        if len(val) > 0:
            rank = (imp_s1['importance'] > val[0]).sum() + 1  # rank dari atas
            print(f"  {feat:<33} {val[0]:>12.4f}   (Rank #{rank}/{len(features_s1)})")
    
    print(f"\n{'=' * 70}")
    print(" Plots tersimpan di: result/scenarios/")
    print(f"   1. importance_scenario1_baseline.png")
    print(f"   2. importance_scenario2_pso_fs.png")
    print(f"   3. importance_scenario3_pso_hp.png")
    print(f"   4. comparison_selected_vs_all.png  <-- Gunakan di presentasi!")
    print(f"{'=' * 70}\n")


if __name__ == '__main__':
    main()
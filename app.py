import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from joblib import load
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score

# ==========================================
# KONFIGURASI PATH & VARIABLE GLOBAL
# ==========================================
# 1. Path Scaler (Disimpan saat preprocessing_improved.py)
SCALER_BASELINE_PATH = 'data/processed_improved/scaler_improved_8param_baseline.pkl'
SCALER_EKSPERIMENTAL_PATH = 'data/processed_improved/scaler_improved_24param_pso.pkl' # Atau rf, sama saja scalernya

# 2. Path Model (Sesuai output train_all_scenarios.py di folder model/scenarios/)
SCENARIO1_MODEL_PATH = 'model/scenarios/model_scenario1_jurnal.pkl'
BASELINE_MODEL_PATH = 'model/scenarios/model_scenario4_baseline_8param.pkl'
EKSPERIMENTAL_MODEL_PATH = 'model/scenarios/model_scenario2_improved_rf.pkl'
EKSPERIMENTAL_COMPLETE_MODEL_PATH = 'model/scenarios/model_scenario3_rf_pso.pkl'

# 3. Path Data Terproses (Sesuai output preprocessing)
# Data Jurnal (Skenario 1)
DATA_PATH_S1 = 'data/processed_jurnal/data_jurnal_24param.pkl'
# Data Improved (Skenario 2, 3, 4)
DATA_PATH_S2 = 'data/processed_improved/data_improved_24param_rf.pkl'
DATA_PATH_S3 = 'data/processed_improved/data_improved_24param_pso.pkl'
DATA_PATH_S4 = 'data/processed_improved/data_improved_8param_baseline.pkl'

# File Raw untuk EDA
BASELINE_FILE = 'data/KualitasAirBaseline.csv'
EKSPERIMENTAL_FILE = 'data/KualitasAirEksperimental.csv'

INTEGER_FEATURES = {"Fecal Coli", "Total coliform"}

# ==========================================
# FUNGSI UTILITY
# ==========================================
def load_raw_data(file_path):
    """Memuat data mentah untuk EDA."""
    try:
        df = pd.read_csv(file_path)
        if len(df.columns) == 1 and ';' in df.columns[0]:
            df = pd.read_csv(file_path, sep=';')
        return df
    except Exception as e:
        return None

def load_assets():
    """Memuat model, scaler, dan data terproses secara terpisah."""
    scalers = {}
    models = {}
    data = {}
    
    try:
        # --- LOAD DATA (4 File Terpisah) ---
        try: data['scenario1_jurnal'] = load(DATA_PATH_S1)
        except: data['scenario1_jurnal'] = None
            
        try: data['exp_no_pso'] = load(DATA_PATH_S2)
        except: data['exp_no_pso'] = None
            
        try: data['exp_pso'] = load(DATA_PATH_S3)
        except: data['exp_pso'] = None
            
        try: data['baseline'] = load(DATA_PATH_S4)
        except: data['baseline'] = None

        # --- LOAD SCALERS ---
        # Scaler biasanya disimpan di folder data/processed_improved/
        try: scalers['baseline'] = load(SCALER_BASELINE_PATH)
        except: scalers['baseline'] = None
            
        try: scalers['eksperimental'] = load(SCALER_EKSPERIMENTAL_PATH)
        except: scalers['eksperimental'] = None
            
        scalers['scenario1_jurnal'] = None # Jurnal tidak pakai scaler

        # --- LOAD MODELS (4 SKENARIO) ---
        # 1. Scenario 1: Baseline Jurnal
        try: models['scenario1_jurnal'] = load(SCENARIO1_MODEL_PATH)
        except: models['scenario1_jurnal'] = None
        
        # 2. Baseline (8 param) - Scenario 4
        try: models['baseline'] = load(BASELINE_MODEL_PATH)
        except: models['baseline'] = None
        
        # 3. Eksperimental (No PSO) - Scenario 2
        try: models['exp_no_pso'] = load(EKSPERIMENTAL_MODEL_PATH)
        except: models['exp_no_pso'] = None
        
        # 4. Eksperimental (PSO) - Scenario 3
        try: models['exp_pso'] = load(EKSPERIMENTAL_COMPLETE_MODEL_PATH)
        except: models['exp_pso'] = None
        
        return scalers, models, data
    except Exception as e:
        st.error(f"Error loading assets: {e}")
        return None, None, None

def inverse_transform_status(prediction):
    """Mengubah kode angka kembali ke label status mutu."""
    mapping = {0: 'Cemar Ringan', 1: 'Cemar Sedang', 2: 'Cemar Berat'}
    return mapping.get(int(prediction), 'Tidak Diketahui')

# ==========================================
# HALAMAN UTAMA STREAMLIT
# ==========================================
st.set_page_config(layout="wide", page_title="Sistem Kualitas Air Yogyakarta")

# --- Sidebar Menu ---
st.sidebar.title("Navigasi")
menu = st.sidebar.radio(
    "Pilih Menu:",
    [
        "🏠 Dashboard EDA (Data Understanding)",
        "🤖 Prediksi & Evaluasi Model"
    ]
)

# ==============================================================================
# MENU 1: DASHBOARD EDA (Data Understanding)
# ==============================================================================
if menu == "🏠 Dashboard EDA (Data Understanding)":
    st.title("📊 Exploratory Data Analysis (EDA)")
    st.markdown("""
    Halaman ini menyajikan analisis statistik awal terhadap data kualitas air **sebelum** preprocessing.
    Tujuannya untuk memahami karakteristik data, mendeteksi outlier, dan melihat keseimbangan kelas.
    """)

    eda_choice = st.selectbox("Pilih Dataset:", ["Baseline (8 Parameter)", "Eksperimental (24 Parameter)"])
    file_path = BASELINE_FILE if eda_choice == "Baseline (8 Parameter)" else EKSPERIMENTAL_FILE
    
    df_raw = load_raw_data(file_path)

    if df_raw is not None:
        # Cari kolom status secara dinamis
        possible_status_cols = ["StatusMutu", "Status Mutu", "Status Mutu Air", "status_mutu", "Kategori"]
        status_col = next((col for col in possible_status_cols if col in df_raw.columns), None)
        
        # Pisahkan numerik
        df_numeric = df_raw.select_dtypes(include=[np.number]).drop(columns=['No'], errors='ignore')

        # 1. BUKTI IMBALANCE
        st.subheader("1. Keseimbangan Kelas Status Mutu")
        col_a, col_b = st.columns([1, 2])
        with col_a:
            if status_col:
                st.write(df_raw[status_col].value_counts())
                st.info("Ketidakseimbangan data dapat mempengaruhi metrik evaluasi (bias ke mayoritas).")
            else:
                st.warning("Kolom Status Mutu tidak ditemukan.")
        with col_b:
            if status_col:
                fig, ax = plt.subplots(figsize=(6, 3))
                sns.countplot(
                    x=df_raw[status_col], 
                    hue=df_raw[status_col],
                    palette='viridis', 
                    legend=False,
                    order=df_raw[status_col].value_counts().index, 
                    ax=ax
                )
                st.pyplot(fig)

        # 2. DISTRIBUSI & OUTLIER
        st.subheader("2. Distribusi Data & Deteksi Outlier")
        if not df_numeric.empty:
            selected_param = st.selectbox("Pilih Parameter:", df_numeric.columns)
            
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**Histogram: {selected_param}**")
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.histplot(df_raw[selected_param], kde=True, color='skyblue', ax=ax)
                st.pyplot(fig)
            with c2:
                st.markdown(f"**Boxplot: {selected_param}**")
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.boxplot(x=df_raw[selected_param], color='lightcoral', ax=ax)
                st.pyplot(fig)
            
            skew_val = df_numeric[selected_param].skew()
            st.metric(f"Skewness {selected_param}", f"{skew_val:.2f}", delta="Normal" if -0.5 < skew_val < 0.5 else "Skewed")

            # 3. STATISTIK DESKRIPTIF
            st.subheader("3. Statistik Deskriptif (Bukti Perbedaan Skala)")
            st.dataframe(df_numeric.describe().T.style.format("{:.2f}"))

            # 4. KORELASI
            st.subheader("4. Matriks Korelasi")
            if st.checkbox("Tampilkan Heatmap Korelasi"):
                fig, ax = plt.subplots(figsize=(10, 8))
                sns.heatmap(df_numeric.corr(), annot=False, cmap='coolwarm', center=0, ax=ax)
                st.pyplot(fig)
        else:
            st.warning("Tidak ada kolom numerik untuk dianalisis.")

    else:
        st.error(f"File dataset tidak ditemukan di path: {file_path}")

# ==============================================================================
# MENU 2: PREDIKSI & EVALUASI MODEL
# ==============================================================================
elif menu == "🤖 Prediksi & Evaluasi Model":
    st.title("💧 Prediksi Kualitas Air Kota Yogyakarta")
    st.markdown("Evaluasi & Perbandingan 4 Skenario Model")

    scalers, models, data = load_assets()

    if models and data: # Scaler opsional, tapi model dan data wajib
        # --- PILIHAN MODEL (4 SKENARIO) ---
        model_options = {
            'scenario1_jurnal': '1. Baseline Jurnal (Replika Metodologi - 24 Param)',
            'baseline': '2. Baseline Komparasi (RF Standar - 8 Param)',
            'exp_no_pso': '3. Eksperimental Improved (RF Tanpa PSO - 24 Param)',
            'exp_pso': '4. Model Usulan (RF + PSO - Seleksi Fitur Optimal)'
        }
        
        selected_key = st.sidebar.selectbox(
            "Pilih Model yang Diuji:",
            options=list(model_options.keys()),
            format_func=lambda x: model_options[x]
        )

        # --- SETUP VARIABEL BERDASARKAN PILIHAN ---
        current_model = models.get(selected_key)
        current_data = data.get(selected_key)
        
        # Tentukan scaler
        if selected_key == 'baseline':
            current_scaler = scalers.get('baseline')
            preprocessing_note = "✅ Improved Preprocessing (Median, Outlier, SMOTE)"
        elif selected_key in ['exp_no_pso', 'exp_pso']:
            current_scaler = scalers.get('eksperimental')
            preprocessing_note = "✅ Improved Preprocessing (Median, Outlier, SMOTE)"
        else:
            current_scaler = None
            preprocessing_note = "⚠️ NO SCALING (sesuai metodologi jurnal)"

        # Validasi
        if current_model is None:
            st.error(f"Model '{model_options[selected_key]}' belum dilatih/tidak ditemukan.")
            st.info("Pastikan path file model sudah benar dan script training sudah dijalankan.")
            st.stop()
        
        if current_data is None:
            st.error(f"Data untuk skenario ini tidak ditemukan.")
            st.stop()

        # Tentukan Fitur
        all_features = current_data['features']
        final_features = getattr(current_model, 'selected_features', all_features)

        # --- HEADER INFO MODEL ---
        st.markdown(f"### 🔥 Model Aktif: {model_options[selected_key]}")
        
        col_info1, col_info2, col_info3 = st.columns(3)
        with col_info1:
            st.metric("Fitur Digunakan", f"{len(final_features)}/{len(all_features)}")
        with col_info2:
            st.metric("Preprocessing", "Lihat detail dibawah", delta=None)
        with col_info3:
            method = current_data.get('preprocessing_method', 'Unknown')
            st.metric("Metode", method)

        st.caption(f"Info Preprocessing: {preprocessing_note}")

        # Info tambahan untuk Skenario 1
        if selected_key == 'scenario1_jurnal':
            with st.expander("ℹ️ Tentang Skenario 1 (Baseline Jurnal)"):
                st.markdown("""
                **Metodologi:**
                - Feature selection (hapus fitur missing tinggi)
                - Hapus missing values (NO imputasi)
                - NO scaling/normalisasi
                - Model: Random Forest max_depth=15
                """)

        col1, col2 = st.columns([5, 4])

        # ---------------------------------------------------------
        # KOLOM KIRI: EVALUASI & METRIK
        # ---------------------------------------------------------
        with col1:
            st.header("🔬 Metrik Evaluasi Model")

            # Ambil Data Test
            X_test = current_data['X_test']
            y_test = current_data['y_test']
            
            # Sesuaikan kolom
            X_test_filtered = X_test[final_features]
            y_pred = current_model.predict(X_test_filtered)
            
            # Hitung akurasi Train (untuk cek overfitting)
            X_train = current_data['X_train']
            y_train = current_data['y_train']
            X_train_filtered = X_train[final_features]
            y_pred_train = current_model.predict(X_train_filtered)

            # --- 1. METRIK GLOBAL + OVERFITTING ANALYSIS ---
            st.subheader("1. Performa & Analisis Overfitting")
            
            acc_train = accuracy_score(y_train, y_pred_train)
            acc_test = accuracy_score(y_test, y_pred)
            overfitting_gap = acc_train - acc_test
            
            prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
            rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
            f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)

            m1, m2, m3 = st.columns(3)
            m1.metric("Akurasi Train", f"{acc_train*100:.2f}%")
            m2.metric("Akurasi Test", f"{acc_test*100:.2f}%")
            
            if overfitting_gap > 0.10:
                m3.metric("Overfitting Gap", f"{overfitting_gap*100:.2f}%", delta="⚠️ High", delta_color="inverse")
            elif overfitting_gap > 0.05:
                m3.metric("Overfitting Gap", f"{overfitting_gap*100:.2f}%", delta="Moderate", delta_color="off")
            else:
                m3.metric("Overfitting Gap", f"{overfitting_gap*100:.2f}%", delta="Good Fit", delta_color="normal")

            m4, m5, m6 = st.columns(3)
            m4.metric("Precision", f"{prec_macro*100:.2f}%")
            m5.metric("Recall", f"{rec_macro*100:.2f}%")
            m6.metric("F1-Score", f"{f1_macro*100:.2f}%")

            # --- 2. LAPORAN PER KELAS ---
            st.subheader("2. Laporan Per Kelas")
            unique_labels = sorted(np.unique(y_test))
            target_names = [inverse_transform_status(i) for i in unique_labels]

            report_dict = classification_report(
                y_test, y_pred, 
                target_names=target_names, 
                output_dict=True, 
                zero_division=0
            )
            report_df = pd.DataFrame(report_dict).transpose()
            class_metrics = report_df.loc[target_names, ['precision', 'recall', 'f1-score', 'support']]
            st.dataframe(class_metrics.style.format("{:.3f}"), use_container_width=True)

            # --- 3. CONFUSION MATRIX ---
            st.subheader("3. Confusion Matrix")
            cm = confusion_matrix(y_test, y_pred, labels=unique_labels)
            
            fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                        xticklabels=target_names, yticklabels=target_names, ax=ax_cm)
            ax_cm.set_xlabel("Prediksi Model")
            ax_cm.set_ylabel("Data Aktual")
            st.pyplot(fig_cm)

            # --- 4. FEATURE IMPORTANCE ---
            if hasattr(current_model, 'feature_importances_'):
                st.subheader("4. Kontribusi Fitur")
                fi = pd.Series(current_model.feature_importances_, index=final_features)
                
                fig_fi, ax_fi = plt.subplots(figsize=(6, 5))
                fi.nlargest(10).sort_values().plot(kind='barh', color='#4CAF50', ax=ax_fi)
                ax_fi.set_title(f"Top 10 Fitur Penting")
                st.pyplot(fig_fi)
                
                with st.expander("Lihat Semua Fitur yang Digunakan"):
                    st.write(final_features)

        # ---------------------------------------------------------
        # KOLOM KANAN: SIMULASI
        # ---------------------------------------------------------
        with col2:
            st.header("🗺️ Simulasi Prediksi Baru")
            st.info("Masukkan data uji lab untuk memprediksi status mutu air.")

            input_data = {}
            
            with st.form("prediction_form"):
                # Menampilkan input form hanya untuk fitur yang ada di model
                # Tapi kita tampilkan semua fitur dataset untuk kelengkapan, 
                # yang tidak dipakai model akan diabaikan.
                
                # Gunakan fitur dari scaler/dataset asli agar input lengkap
                input_features = all_features 
                
                cols = st.columns(2)
                for i, feat in enumerate(input_features):
                    with cols[i % 2]:
                        label = f"**{feat}**" if feat in final_features else f"{feat} (tidak dipakai)"
                        
                        if feat in INTEGER_FEATURES:
                            input_data[feat] = st.number_input(label, min_value=0, step=1, key=f"input_{feat}")
                        else:
                            input_data[feat] = st.number_input(label, min_value=0.0, step=0.01, format="%.2f", key=f"input_{feat}")
                
                submitted = st.form_submit_button("🔍 Prediksi Status Mutu")

            if submitted:
                try:
                    # 1. Buat DataFrame Input
                    input_df = pd.DataFrame([input_data])[input_features]
                    
                    # 2. Scaling (jika ada scaler)
                    if current_scaler:
                        # Scaler expect input shape sesuai saat fit
                        scaled_arr = current_scaler.transform(input_df)
                        scaled_df = pd.DataFrame(scaled_arr, columns=input_features)
                        final_input = scaled_df[final_features]
                    else:
                        # No scaling (Scenario 1)
                        final_input = input_df[final_features]
                    
                    # 3. Prediksi
                    pred_code = int(current_model.predict(final_input)[0])
                    pred_label = inverse_transform_status(pred_code)
                    
                    # 4. Tampilkan Hasil
                    if pred_code == 0:
                        st.success(f"### Hasil: {pred_label}")
                    elif pred_code == 1:
                        st.warning(f"### Hasil: {pred_label}")
                    else:
                        st.error(f"### Hasil: {pred_label}")
                        
                    st.caption(f"Kode Kelas: {pred_code} | Model: {model_options[selected_key]}")
                    
                except Exception as e:
                    st.error(f"Terjadi kesalahan saat prediksi. Pastikan semua input terisi.")
                    st.error(f"Error detail: {e}")

    else:
        st.warning("Model atau Data belum tersedia.")
        st.info("Jalankan `python src/train_all_scenarios.py` di terminal untuk menghasilkan file model.")
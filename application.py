# app/streamlit_app_FIXED.py
# Deteksi kelas sebenarnya dari data mentah (sebelum preprocessing)

import streamlit as st
import pandas as pd
import numpy as np
from joblib import load

# Konfigurasi
st.set_page_config(
    page_title="Klasifikasi Kualitas Air - RF+PSO",
    page_icon="💧",
    layout="wide"
)

MODEL_PATH = 'model/scenarios/model_scenario_3_-_pso_hp+fs.pkl'
DATA_PATH = 'data/processed_improved/data_improved_24param.pkl'

# Features 24 parameter
ALL_FEATURES = [
    'TSS', 'DO', 'BOD', 'COD', 'Fosfat', 'Fecal Coli', 'pH', 'NO3_N',
    'Tembaga (Cu) terlarut', 'Seng (Zn) terlarut', 'Sulfat', 'Amonia NH3-N',
    'Fluorida', 'Sulfida', 'Sianida', 'Klorin bebas', 'Kadmium (Cd)',
    'Timbal terlarut (Pb)', 'Kromium heksavalen', 'Deterjen', 'Fenol',
    'TDS', 'NO2_N', 'Total coliform'
]

INTEGER_FEATURES = {"Fecal Coli", "Total coliform"}

# =============================================================================
# FUNGSI UTILITY
# =============================================================================

@st.cache_resource
def load_model_and_assets():
    """Load model dan data"""
    try:
        model = load(MODEL_PATH)
        data = load(DATA_PATH)
        
        scaler = data.get('scaler')
        imputer = data.get('imputer')
        selected_features = getattr(model, 'selected_features', ALL_FEATURES)
        
        return model, scaler, imputer, selected_features, data
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None, None, None

def inverse_transform_status(prediction):
    """Konversi kode numerik ke label"""
    mapping = {0: 'Cemar Ringan', 1: 'Cemar Sedang', 2: 'Cemar Berat'}
    return mapping.get(int(prediction), 'Tidak Diketahui')

def find_actual_class_from_raw(input_row, raw_data, selected_features_only=False, tolerance=0.01):
    if raw_data is None:
        return None
    
    try:
        X_raw = raw_data.get('X_raw')
        y_raw = raw_data.get('y_raw')
        
        if X_raw is None or y_raw is None:
            return None
        
        # Tentukan kolom mana yang akan dibandingkan
        if selected_features_only:
            compare_cols = [col for col in selected_features if col in input_row.index and col in X_raw.columns]
        else:
            compare_cols = []
            for col in input_row.index:
                if col in X_raw.columns:
                    if col in selected_features:
                        compare_cols.append(col)
                    elif input_row[col] != 0:
                        compare_cols.append(col)
        
        if len(compare_cols) == 0:
            return None
        
        # Bandingkan dengan semua baris di X_raw
        for idx, row in X_raw.iterrows():
            match = True
            
            for col in compare_cols:
                val_input = input_row[col]
                val_raw = row[col]
                
                # Integer features
                if col in INTEGER_FEATURES:
                    if int(val_input) != int(val_raw):
                        match = False
                        break
                else:
                    # Float features dengan toleransi
                    if abs(val_input - val_raw) > tolerance:
                        match = False
                        break
            
            if match:
                return int(y_raw.iloc[idx])
        
        return None
    
    except Exception as e:
        return None

# =============================================================================
# LOAD MODEL
# =============================================================================

model, scaler, imputer, selected_features, data = load_model_and_assets()

if model is None:
    st.error("❌ Model belum tersedia!")
    st.info("Jalankan training: `python train_modelling_FIXED.py`")
    st.stop()

# =============================================================================
# SIDEBAR
# =============================================================================

with st.sidebar:
    st.header("ℹ️ Informasi Model")
    
    st.markdown(f"""
    **Model:** Random Forest + PSO  
    **Total Parameter:** {len(ALL_FEATURES)}  
    **Fitur Terpilih PSO:** {len(selected_features)}
    """)
    
    with st.expander("📋 Fitur yang Dipilih PSO"):
        for i, feat in enumerate(selected_features, 1):
            st.write(f"{i}. {feat}")
    
    if hasattr(model, 'best_hyperparameters'):
        with st.expander("⚙️ Hyperparameter Optimal"):
            hp = model.best_hyperparameters
            st.markdown(f"""
            - **n_estimators:** {hp.get('n_estimators', 'N/A')}
            - **max_depth:** {hp.get('max_depth', 'N/A')}
            - **min_samples_split:** {hp.get('min_samples_split', 'N/A')}
            - **min_samples_leaf:** {hp.get('min_samples_leaf', 'N/A')}
            """)

# =============================================================================
# HEADER
# =============================================================================

st.title("💧 Klasifikasi Status Mutu Air Kota Yogyakarta")
st.markdown("---")

# =============================================================================
# TABS
# =============================================================================

tab_manual, tab_csv = st.tabs(["✍️ Input Manual", "📂 Upload CSV"])

# -----------------------------------------------------------------------------
# TAB 1: INPUT MANUAL
# -----------------------------------------------------------------------------

with tab_manual:
    st.subheader("🔍 Masukkan Parameter Kualitas Air")
    
    st.info(f"💡 **Tips:** Anda hanya perlu mengisi **{len(selected_features)} fitur yang dipilih PSO** (ditandai ✅) untuk mendapatkan prediksi dan kelas aktual. Parameter lain bisa diabaikan (biarkan 0).")
    
    with st.form("prediction_form"):
        input_data = {}
        cols = st.columns(3)
        
        for i, feat in enumerate(ALL_FEATURES):
            with cols[i % 3]:
                if feat in selected_features:
                    label = f"**{feat}** ✅"
                else:
                    label = f"{feat}"
                
                if feat in INTEGER_FEATURES:
                    input_data[feat] = st.number_input(
                        label, min_value=0, step=1, value=0, key=f"in_{feat}"
                    )
                else:
                    input_data[feat] = st.number_input(
                        label, min_value=0.0, step=0.01, format="%.4f",
                        value=0.0, key=f"in_{feat}"
                    )
        
        submitted = st.form_submit_button("🔍 Klasifikasi", type="primary", use_container_width=True)

    if submitted:
        try:
            input_series = pd.Series(input_data)
            
            # DETEKSI KELAS SEBENARNYA dari data mentah
            actual_class = find_actual_class_from_raw(input_series, data, selected_features_only=True)
            actual_label = inverse_transform_status(actual_class) if actual_class is not None else "-"
            
            # Preprocessing untuk prediksi
            input_df = pd.DataFrame([input_data])[ALL_FEATURES]
            
            if imputer:
                input_imputed = imputer.transform(input_df)
                input_df = pd.DataFrame(input_imputed, columns=ALL_FEATURES)
            
            scaled_arr = scaler.transform(input_df)
            final_input = pd.DataFrame(scaled_arr, columns=ALL_FEATURES)[selected_features]
            
            # Prediksi
            pred_code = int(model.predict(final_input)[0])
            pred_proba = model.predict_proba(final_input)[0]
            
            pred_label = inverse_transform_status(pred_code)
            confidence = np.max(pred_proba) * 100

            # Tampilkan hasil
            st.divider()
            
            res_col1, res_col2, res_col3 = st.columns([2, 1, 1])
            
            with res_col1:
                if pred_code == 0:
                    st.success(f"### Hasil Prediksi: {pred_label}")
                elif pred_code == 1:
                    st.warning(f"### Hasil Prediksi: {pred_label}")
                else:
                    st.error(f"### Hasil Prediksi: {pred_label}")
            
            with res_col2:
                st.metric("Probability", f"{confidence:.2f}%")
            
            with res_col3:
                st.metric("Data Aktual", actual_label)
            
            # Info tambahan
            if actual_class is not None:
                st.success(f"✅ Data ditemukan di dataset berdasarkan **{len(selected_features)} fitur terpilih PSO**")
                if pred_code == actual_class:
                    st.success("✅ Prediksi BENAR")
                else:
                    st.error(f"❌ Prediksi SALAH (Seharusnya: {actual_label})")
            
        except Exception as e:
            st.error(f"Error: {e}")

# -----------------------------------------------------------------------------
# TAB 2: UPLOAD CSV
# -----------------------------------------------------------------------------

with tab_csv:
    st.subheader("📂 Upload Data Kualitas Air")
    
    st.info("Upload file CSV dengan parameter kualitas air untuk klasifikasi batch")
    
    uploaded_file = st.file_uploader("Pilih File CSV", type=['csv'])
    
    if uploaded_file is not None:
        try:
            df_batch = pd.read_csv(uploaded_file)
            if len(df_batch.columns) < 2:
                uploaded_file.seek(0)
                df_batch = pd.read_csv(uploaded_file, sep=';')

            st.success(f"✅ File berhasil diupload: {df_batch.shape[0]} baris × {df_batch.shape[1]} kolom")

            label_columns = ['Status Mutu Air', 'StatusMutu_Encoded', 'Label', 'Kelas']
            actual_label_col = None
            for col in label_columns:
                if col in df_batch.columns:
                    actual_label_col = col
                    break
            
            missing_features = [col for col in selected_features if col not in df_batch.columns]
            
            if missing_features:
                st.error(f"❌ Fitur terpilih PSO berikut hilang: {missing_features}")
            else:
                st.markdown("#### Preview Data")
                
                preview_df = df_batch.copy()
                rename_dict = {}
                for col in df_batch.columns:
                    if col in selected_features:
                        rename_dict[col] = f"✅ {col}"
                    elif col in label_columns:
                        rename_dict[col] = f"🏷️ {col}"
                
                preview_display = preview_df.rename(columns=rename_dict)
                
                if actual_label_col:
                    st.info(f"✅ File memiliki kolom label: **{actual_label_col}**")
                else:
                    st.info("ℹ️ File tidak memiliki kolom label. Sistem akan mencari dari dataset.")
                
                st.dataframe(preview_display.head(10), use_container_width=True)
                
                if st.button("🚀 Jalankan Klasifikasi", type="primary", use_container_width=True):
                    with st.spinner("Processing..."):
                        X_batch = df_batch[selected_features].copy()
                        
                        X_batch_full = pd.DataFrame(0, index=X_batch.index, columns=ALL_FEATURES)
                        for col in selected_features:
                            X_batch_full[col] = X_batch[col]
                        
                        if imputer:
                            X_batch_imputed = imputer.transform(X_batch_full)
                            X_batch_full = pd.DataFrame(X_batch_imputed, columns=ALL_FEATURES)
                        
                        scaled_arr = scaler.transform(X_batch_full)
                        final_batch = pd.DataFrame(scaled_arr, columns=ALL_FEATURES)[selected_features]
                        
                        preds = model.predict(final_batch)
                        probas = model.predict_proba(final_batch)
                        
                        result_df = df_batch[selected_features].copy()
                        result_df['Hasil Prediksi'] = [inverse_transform_status(p) for p in preds]
                        result_df['Probability (%)'] = [round(np.max(probas[i]) * 100, 2) for i in range(len(preds))]
                        
                        if actual_label_col is not None:
                            st.info(f"📌 Menggunakan kelas dari kolom: **{actual_label_col}**")
                            
                            if actual_label_col == 'Status Mutu Air':
                                status_mapping = {'ringan': 0, 'sedang': 1, 'berat': 2}
                                actual_encoded = df_batch[actual_label_col].str.lower().map(status_mapping)
                                result_df['Kelas Aktual'] = [
                                    inverse_transform_status(val) if pd.notna(val) else '-' 
                                    for val in actual_encoded
                                ]
                            elif actual_label_col == 'StatusMutu_Encoded':
                                result_df['Kelas Aktual'] = [
                                    inverse_transform_status(val) if pd.notna(val) else '-' 
                                    for val in df_batch[actual_label_col]
                                ]
                            else:
                                result_df['Kelas Aktual'] = df_batch[actual_label_col].fillna('-')
                        
                        else:
                            st.info("📌 Mencari kelas aktual dari dataset...")
                            
                            kelas_list = []
                            match_count = 0
                            
                            for idx, row in X_batch.iterrows():
                                actual_class = find_actual_class_from_raw(row, data, selected_features_only=True)
                                if actual_class is not None:
                                    kelas_list.append(inverse_transform_status(actual_class))
                                    match_count += 1
                                else:
                                    kelas_list.append('-')
                            
                            result_df['Kelas Aktual'] = kelas_list
                            
                            if match_count > 0:
                                st.success(f"✅ Ditemukan {match_count} dari {len(X_batch)} data yang cocok")
                            else:
                                st.warning("⚠️ Tidak ada data yang cocok dengan dataset")
                        
                        st.markdown("#### 📋 Hasil Klasifikasi")
                        st.dataframe(result_df, use_container_width=True, height=400)
                        
                        csv = result_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="💾 Download Hasil CSV",
                            data=csv,
                            file_name='hasil_klasifikasi.csv',
                            mime='text/csv',
                            use_container_width=True
                        )

        except Exception as e:
            st.error(f"Error: {e}")
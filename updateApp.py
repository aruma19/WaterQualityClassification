# app/streamlit_app_FIXED.py

import streamlit as st
import pandas as pd
import numpy as np
from joblib import load
import math

st.set_page_config(
    page_title="Klasifikasi Kualitas Air - RF+PSO",
    page_icon="💧",
    layout="wide"
)

MODEL_PATH = 'model/scenarios/model_scenario_3_-_pso_hp+fs.pkl'
DATA_PATH  = 'data/processed_improved/data_improved_24param.pkl'

ALL_FEATURES = [
    'TSS', 'DO', 'BOD', 'COD', 'Fosfat', 'Fecal Coli', 'pH', 'NO3_N',
    'Tembaga (Cu) terlarut', 'Seng (Zn) terlarut', 'Sulfat', 'Amonia NH3-N',
    'Fluorida', 'Sulfida', 'Sianida', 'Klorin bebas', 'Kadmium (Cd)',
    'Timbal terlarut (Pb)', 'Kromium heksavalen', 'Deterjen', 'Fenol',
    'TDS', 'NO2_N', 'Total coliform'
]

INTEGER_FEATURES = {"Fecal Coli", "Total coliform"}

# 8 parameter inti Indeks Pencemaran (PermenLHK No. 27 Tahun 2021)
IP_CORE_PARAMS = ['TSS', 'DO', 'BOD', 'COD', 'Fosfat', 'Fecal Coli', 'pH', 'NO3_N']

# Baku Mutu PP No. 22 Tahun 2021 – Kelas II
BAKU_MUTU = {
    'TSS':        {'nilai': 50,   'satuan': 'mg/L',      'tipe': 'max'},
    'DO':         {'nilai': 4,    'satuan': 'mg/L',       'tipe': 'min'},
    'BOD':        {'nilai': 3,    'satuan': 'mg/L',       'tipe': 'max'},
    'COD':        {'nilai': 25,   'satuan': 'mg/L',       'tipe': 'max'},
    'Fosfat':     {'nilai': 0.2,  'satuan': 'mg/L',       'tipe': 'max'},
    'Fecal Coli': {'nilai': 1000, 'satuan': 'CFU/100mL',  'tipe': 'max'},
    'pH':         {'nilai': None, 'satuan': '',            'tipe': 'range', 'min': 6, 'max': 9},
    'NO3_N':      {'nilai': 10,   'satuan': 'mg/L',       'tipe': 'max'},
}

# =============================================================================
# FUNGSI UTILITY
# =============================================================================

@st.cache_resource
def load_model_and_assets():
    try:
        model = load(MODEL_PATH)
        data  = load(DATA_PATH)
        scaler            = data.get('scaler')
        imputer           = data.get('imputer')
        selected_features = getattr(model, 'selected_features', ALL_FEATURES)
        return model, scaler, imputer, selected_features, data
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None, None, None


def inverse_transform_status(prediction):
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

        if selected_features_only:
            compare_cols = [c for c in selected_features if c in input_row.index and c in X_raw.columns]
        else:
            compare_cols = []
            for col in input_row.index:
                if col in X_raw.columns:
                    if col in selected_features or input_row[col] != 0:
                        compare_cols.append(col)

        if not compare_cols:
            return None

        for idx, row in X_raw.iterrows():
            match = True
            for col in compare_cols:
                vi, vr = input_row[col], row[col]
                if col in INTEGER_FEATURES:
                    if int(vi) != int(vr):
                        match = False; break
                else:
                    if abs(vi - vr) > tolerance:
                        match = False; break
            if match:
                return int(y_raw.iloc[idx])
        return None
    except Exception:
        return None


# =============================================================================
# INDEKS PENCEMARAN – PermenLHK No. 27/2021 & Kepmen LH No. 115/2003
#
# Hanya menggunakan 8 parameter inti (IP_CORE_PARAMS).
#
# Langkah:
#   1. Hitung Ci/Lij dasar
#        - max  : Ci / Lij
#        - min  : Lij / Ci  (DO: makin rendah DO → rasio makin besar)
#        - range: (pH) deviasi dari pH netral=7 dibagi setengah-lebar rentang
#   2. Transformasi log jika Ci/Lij > 1:  baru = 1 + 5·log₁₀(Ci/Lij)
#   3. R = rata-rata semua nilai koreksi, M = nilai maksimum
#   4. IP = √( (M² + R²) / 2 )
# =============================================================================

def hitung_ci_lij_dasar(param, ci):
    if param not in BAKU_MUTU:
        return None
    bm   = BAKU_MUTU[param]
    tipe = bm['tipe']

    if ci is None:
        return 0.0

    if tipe == 'max':
        lij = bm['nilai']
        return 0.0 if lij == 0 else ci / lij

    elif tipe == 'min':          # DO
        lij = bm['nilai']
        if ci <= 0:
            return float('inf')
        return lij / ci          # rasio = 1 tepat di baku mutu; >1 buruk; <1 baik

    elif tipe == 'range':        # pH
        ph_min     = bm['min']   # 6
        ph_max     = bm['max']   # 9
        ph_neutral = 7.0

        if ph_min <= ci <= ph_max:
            half = (ph_neutral - ph_min) if ci <= ph_neutral else (ph_max - ph_neutral)
            return abs(ci - ph_neutral) / half
        elif ci < ph_min:
            return (ph_min - ci) / ph_min + 1
        else:
            return (ci - ph_max) / ph_max + 1

    return 0.0


def transformasi_log(rasio):
    """
    Transformasi logaritmik jika Ci/Lij > 1:
        baru = 1 + 5 · log₁₀(Ci/Lij)
    Jika ≤ 1, nilai rasio tetap digunakan.
    """
    if rasio > 1.0:
        return 1 + 5 * math.log10(rasio)
    return rasio


def hitung_indeks_pencemaran(input_dict):
    """
    Hitung IP dari 8 parameter inti.
    """
    detail_rows       = []
    nilai_koreksi_list = []

    for param in IP_CORE_PARAMS:
        ci = input_dict.get(param)
        if ci is None:
            continue

        rasio_dasar  = hitung_ci_lij_dasar(param, ci)
        if rasio_dasar is None:
            continue

        nilai_koreksi = transformasi_log(rasio_dasar)
        nilai_koreksi_list.append(nilai_koreksi)

        bm = BAKU_MUTU[param]
        if bm['tipe'] == 'range':
            bm_str = f"{bm['min']} – {bm['max']} {bm['satuan']}"
        elif bm['tipe'] == 'min':
            bm_str = f"≥ {bm['nilai']} {bm['satuan']}"
        else:
            bm_str = f"≤ {bm['nilai']} {bm['satuan']}"

        detail_rows.append({
            'Parameter':        param,
            'Nilai Input':      ci,
            'Baku Mutu':        bm_str,
            'Ci/Lij Dasar':     round(rasio_dasar, 4),
            'Log Transform':    "✅ Ya" if rasio_dasar > 1.0 else "—",
            'Ci/Lij Koreksi':   round(nilai_koreksi, 4),
        })

    if not nilai_koreksi_list:
        return None

    M  = max(nilai_koreksi_list)
    R  = np.mean(nilai_koreksi_list)
    IP = math.sqrt((M**2 + R**2) / 2)

    if IP <= 1.0:
        klasifikasi, ip_kode = 'Memenuhi Baku Mutu', -1
    elif IP <= 5.0:
        klasifikasi, ip_kode = 'Cemar Ringan', 0
    elif IP <= 10.0:
        klasifikasi, ip_kode = 'Cemar Sedang', 1
    else:
        klasifikasi, ip_kode = 'Cemar Berat', 2

    return {
        'IP':          round(IP, 4),
        'klasifikasi': klasifikasi,
        'ip_kode':     ip_kode,
        'M':           round(M, 4),
        'R':           round(R, 4),
        'detail':      pd.DataFrame(detail_rows),
        'n_param':     len(nilai_koreksi_list),
    }


# =============================================================================
# LOAD MODEL
# =============================================================================

model, scaler, imputer, selected_features, data = load_model_and_assets()

if model is None:
    st.error("❌ Model belum tersedia!")
    st.info("Jalankan training: `python train_modelling_FIXED.py`")
    st.stop()

# Parameter yang ditampilkan di form:
#   union( PSO features, 8 IP core params ) tanpa duplikat
form_params_ordered = list(dict.fromkeys(selected_features + IP_CORE_PARAMS))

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

    with st.expander("📋 Fitur yang Dipilih PSO", expanded=False):
        for i, feat in enumerate(selected_features, 1):
            st.write(f"{i}. {feat}")

    # ── Hasil Optimasi Hyperparameter (langsung di bawah fitur PSO) ──────────
    st.markdown("---")
    st.markdown("#### ⚙️ Hasil Optimasi Hyperparameter PSO")

    # Training code menyimpan sebagai  model.best_params  (bukan best_hyperparameters)
    hp = getattr(model, 'best_params', None)

    if hp:
        hp_df = pd.DataFrame({
            'Parameter': ['n_estimators', 'max_depth', 'min_samples_split', 'min_samples_leaf'],
            'Nilai':     [
                hp.get('n_estimators',     'N/A'),
                hp.get('max_depth',        'N/A'),
                hp.get('min_samples_split','N/A'),
                hp.get('min_samples_leaf', 'N/A'),
            ]
        })
        st.table(hp_df.set_index('Parameter'))
        if hasattr(model, 'best_score'):
            st.metric("Skor Terbaik PSO", f"{model.best_score:.4f}")
    else:
        st.info("Informasi hyperparameter tidak tersedia pada model ini.")

    st.markdown("---")
    st.caption(
        "**Acuan IP:** PermenLHK No. 27/2021 + Kepmen LH No. 115/2003  \n"
        "**Baku Mutu:** PP No. 22/2021 Kelas II"
    )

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

    ip_only_params = [p for p in IP_CORE_PARAMS if p not in selected_features]
    total_form     = len(selected_features) + len(ip_only_params)

    st.info(
        f"💡 Form menampilkan **{len(selected_features)} parameter PSO** (🤖 prediksi RF) "
        f"dan **{len(ip_only_params)} parameter inti IP** yang belum ada di PSO (📐 validasi IP). "
        f"Total input: **{total_form} parameter**."
    )

    with st.form("prediction_form"):

        # ── Grup 1: Parameter terpilih PSO ───────────────────────────────────
        st.markdown("##### 🤖 Parameter Model RF+PSO")
        input_data_pso = {}
        cols_rf = st.columns(3)
        for i, feat in enumerate(selected_features):
            with cols_rf[i % 3]:
                tag = " *(juga inti IP)*" if feat in IP_CORE_PARAMS else ""
                lbl = f"**{feat}**{tag}"
                if feat in INTEGER_FEATURES:
                    input_data_pso[feat] = st.number_input(
                        lbl, min_value=0, step=1, value=0, key=f"rf_{feat}",
                        help="Bilangan bulat (integer)"
                    )
                else:
                    input_data_pso[feat] = st.number_input(
                        lbl, min_value=0.0, step=0.01, format="%.4f",
                        value=0.0, key=f"rf_{feat}",
                        help="Angka desimal — contoh: 0.05 atau 1.2500"
                    )

        # ── Grup 2: Parameter inti IP yang belum ada di PSO ──────────────────
        input_data_ip_extra = {}
        if ip_only_params:
            st.markdown("---")
            st.markdown(
                "##### 📐 Parameter Inti Indeks Pencemaran "
                "*(tidak masuk model RF, hanya untuk validasi IP)*"
            )
            cols_ip = st.columns(3)
            for i, feat in enumerate(ip_only_params):
                with cols_ip[i % 3]:
                    if feat in INTEGER_FEATURES:
                        input_data_ip_extra[feat] = st.number_input(
                            f"**{feat}**", min_value=0, step=1, value=0,
                            key=f"ip_{feat}", help="Bilangan bulat (integer)"
                        )
                    else:
                        input_data_ip_extra[feat] = st.number_input(
                            f"**{feat}**", min_value=0.0, step=0.01, format="%.4f",
                            value=0.0, key=f"ip_{feat}",
                            help="Angka desimal — contoh: 0.05 atau 1.2500"
                        )

        submitted = st.form_submit_button(
            "🔍 Klasifikasi", type="primary", use_container_width=True
        )

    if submitted:
        try:
            # Gabungkan semua input IP (PSO + IP extra)
            input_all_ip = {**input_data_pso, **input_data_ip_extra}

            # Bangun input lengkap 24 parameter
            input_data_full = {feat: 0 for feat in ALL_FEATURES}
            for feat in selected_features:
                input_data_full[feat] = input_data_pso[feat]

            # Cari kelas aktual dari dataset
            actual_class = find_actual_class_from_raw(
                pd.Series(input_data_pso), data, selected_features_only=True
            )
            actual_label = inverse_transform_status(actual_class) if actual_class is not None else "-"

            # Preprocessing & Prediksi RF
            input_df = pd.DataFrame([input_data_full])[ALL_FEATURES]
            if imputer:
                input_df = pd.DataFrame(imputer.transform(input_df), columns=ALL_FEATURES)
            scaled_arr  = scaler.transform(input_df)
            final_input = pd.DataFrame(scaled_arr, columns=ALL_FEATURES)[selected_features]

            pred_code  = int(model.predict(final_input)[0])
            pred_proba = model.predict_proba(final_input)[0]
            pred_label = inverse_transform_status(pred_code)
            confidence = np.max(pred_proba) * 100

            # Hitung Indeks Pencemaran (8 parameter inti)
            ip_result = hitung_indeks_pencemaran(input_all_ip)

            # ─────────────────────────────────────────────────────────────────
            # TAMPILKAN HASIL
            # ─────────────────────────────────────────────────────────────────
            st.divider()
            st.markdown("## 📊 Hasil Prediksi & Perbandingan")

            col_rf, col_ip, col_aktual = st.columns(3)

            with col_rf:
                st.markdown("### 🤖 Model RF+PSO")
                if pred_code == 0:   st.success(f"**{pred_label}**")
                elif pred_code == 1: st.warning(f"**{pred_label}**")
                else:                st.error(f"**{pred_label}**")
                st.metric("Kepercayaan", f"{confidence:.2f}%")

            with col_ip:
                st.markdown("### 📐 Indeks Pencemaran")
                if ip_result:
                    kls = ip_result['klasifikasi']
                    if ip_result['ip_kode'] == -1:   st.info(f"**{kls}**")
                    elif ip_result['ip_kode'] == 0:  st.success(f"**{kls}**")
                    elif ip_result['ip_kode'] == 1:  st.warning(f"**{kls}**")
                    else:                             st.error(f"**{kls}**")
                    st.metric("Nilai IP", f"{ip_result['IP']:.4f}")
                else:
                    st.info("Isi 8 parameter inti IP untuk menghitung")

            with col_aktual:
                st.markdown("### 📋 Data Aktual")
                if actual_class is not None:
                    if actual_class == 0:   st.success(f"**{actual_label}**")
                    elif actual_class == 1: st.warning(f"**{actual_label}**")
                    else:                   st.error(f"**{actual_label}**")
                    st.metric("Sumber", "Dataset")
                else:
                    st.info("**Tidak ditemukan**")
                    st.caption("Tidak cocok dengan data di dataset")

            # ── Status Validasi ───────────────────────────────────────────────
            st.markdown("---")
            st.markdown("#### ✅ Status Validasi")
            vcol1, vcol2 = st.columns(2)

            with vcol1:
                if actual_class is not None:
                    if pred_code == actual_class:
                        st.success("✅ RF vs Aktual: **BENAR**")
                    else:
                        st.error(f"❌ RF vs Aktual: **SALAH** (Seharusnya: {actual_label})")
                else:
                    st.info("ℹ️ Kelas aktual tidak ditemukan di dataset")

            with vcol2:
                if ip_result:
                    ref_code  = actual_class if actual_class is not None else pred_code
                    ref_label = actual_label if actual_class is not None else pred_label
                    ref_type  = "Aktual" if actual_class is not None else "RF"
                    if ip_result['ip_kode'] == -1:
                        st.info("ℹ️ IP: Memenuhi Baku Mutu *(tidak sebanding langsung dengan label cemar)*")
                    elif ip_result['ip_kode'] == ref_code:
                        st.success(f"✅ IP vs {ref_type}: **KONSISTEN**")
                    else:
                        st.warning(
                            f"⚠️ IP vs {ref_type}: **BERBEDA**  \n"
                            f"IP → {ip_result['klasifikasi']} | {ref_type} → {ref_label}"
                        )

            # ── Detail Perhitungan IP ─────────────────────────────────────────
            if ip_result:
                with st.expander("🔎 Detail Perhitungan Indeks Pencemaran (PermenLHK No. 27/2021)"):
                    st.markdown(f"""
**Metode:** Kepmen LH No. 115/2003 &nbsp;|&nbsp; **Parameter dihitung:** {ip_result['n_param']} dari 8 inti

**Langkah-langkah:**
1. Hitung **Ci/Lij dasar** per parameter (khusus DO: `Lij/Ci`; pH: deviasi dari netral=7)
2. Jika **Ci/Lij > 1** → transformasi log: `1 + 5 × log₁₀(Ci/Lij)`
3. **R** = rata-rata semua Ci/Lij koreksi &nbsp;|&nbsp; **M** = nilai maksimum
4. **IP = √( (M² + R²) / 2 )**

| Komponen | Nilai |
|---|---|
| (Ci/Lij) Maks *(M)* | **{ip_result['M']}** |
| (Ci/Lij) Rata-rata *(R)* | **{ip_result['R']}** |
| **Indeks Pencemaran (IP)** | **{ip_result['IP']}** |
| **Klasifikasi** | **{ip_result['klasifikasi']}** |

**Kriteria:** 0–1 Memenuhi BM &nbsp;·&nbsp; 1–5 Cemar Ringan &nbsp;·&nbsp; 5–10 Cemar Sedang &nbsp;·&nbsp; >10 Cemar Berat  
**Baku Mutu:** PP No. 22/2021 Kelas II
""")
                    st.markdown("**Detail Rasio Ci/Lij per Parameter:**")

                    def highlight_exceeded(row):
                        color = 'background-color: #FFDADA' if row['Ci/Lij Dasar'] > 1 else ''
                        return [color] * len(row)

                    st.dataframe(
                        ip_result['detail'].style.apply(highlight_exceeded, axis=1),
                        use_container_width=True, hide_index=True
                    )

            # ── Probabilitas per kelas ────────────────────────────────────────
            with st.expander("📈 Probabilitas Per Kelas (Model RF)"):
                prob_df = pd.DataFrame({
                    'Kelas': ['Cemar Ringan', 'Cemar Sedang', 'Cemar Berat'],
                    'Probabilitas (%)': [round(p * 100, 2) for p in pred_proba]
                })
                st.dataframe(prob_df, use_container_width=True, hide_index=True)

        except Exception as e:
            st.error(f"Error: {e}")
            st.exception(e)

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

            label_columns    = ['Status Mutu Air', 'StatusMutu_Encoded', 'Label', 'Kelas']
            actual_label_col = next((c for c in label_columns if c in df_batch.columns), None)
            missing_features = [c for c in selected_features if c not in df_batch.columns]

            if missing_features:
                st.error(f"❌ Fitur terpilih PSO berikut hilang dari CSV: {missing_features}")
            else:
                st.markdown("#### Preview Data")
                rename_dict = {}
                for col in df_batch.columns:
                    if col in selected_features:
                        rename_dict[col] = f"🤖 {col}"
                    elif col in IP_CORE_PARAMS:
                        rename_dict[col] = f"📐 {col}"
                    elif col in label_columns:
                        rename_dict[col] = f"🏷️ {col}"
                st.dataframe(df_batch.rename(columns=rename_dict).head(10), use_container_width=True)

                if actual_label_col:
                    st.info(f"✅ Kolom label ditemukan: **{actual_label_col}**")
                else:
                    st.info("ℹ️ Tidak ada kolom label. Sistem akan mencari dari dataset.")

                if st.button("🚀 Jalankan Klasifikasi", type="primary", use_container_width=True):
                    with st.spinner("Processing..."):
                        # Prediksi RF
                        X_batch = df_batch[selected_features].copy()
                        X_full  = pd.DataFrame(0, index=X_batch.index, columns=ALL_FEATURES)
                        for col in selected_features:
                            X_full[col] = X_batch[col]
                        if imputer:
                            X_full = pd.DataFrame(imputer.transform(X_full), columns=ALL_FEATURES)
                        scaled_arr  = scaler.transform(X_full)
                        final_batch = pd.DataFrame(scaled_arr, columns=ALL_FEATURES)[selected_features]

                        preds  = model.predict(final_batch)
                        probas = model.predict_proba(final_batch)

                        result_df = df_batch[selected_features].copy()
                        result_df['Hasil Prediksi (RF)'] = [inverse_transform_status(p) for p in preds]
                        result_df['Probability RF (%)']  = [
                            round(np.max(probas[i]) * 100, 2) for i in range(len(preds))
                        ]

                        # Indeks Pencemaran per baris (jika kolom IP tersedia)
                        ip_core_in_csv = [p for p in IP_CORE_PARAMS if p in df_batch.columns]
                        ip_klas_list, ip_nilai_list = [], []
                        for _, row in df_batch.iterrows():
                            ip_r = hitung_indeks_pencemaran(row.to_dict())
                            if ip_r:
                                ip_klas_list.append(ip_r['klasifikasi'])
                                ip_nilai_list.append(ip_r['IP'])
                            else:
                                ip_klas_list.append('-')
                                ip_nilai_list.append('-')
                        result_df['Indeks Pencemaran (IP)'] = ip_nilai_list
                        result_df['Klasifikasi IP']         = ip_klas_list

                        if len(ip_core_in_csv) < 8:
                            st.warning(
                                f"⚠️ Hanya {len(ip_core_in_csv)}/8 parameter inti IP ada di CSV. "
                                f"Kolom berikut tidak ditemukan: "
                                f"{[p for p in IP_CORE_PARAMS if p not in df_batch.columns]}"
                            )

                        # Kelas aktual
                        if actual_label_col:
                            st.info(f"📌 Menggunakan kolom: **{actual_label_col}**")
                            if actual_label_col == 'Status Mutu Air':
                                enc = df_batch[actual_label_col].str.lower().map(
                                    {'ringan': 0, 'sedang': 1, 'berat': 2}
                                )
                                result_df['Kelas Aktual'] = [
                                    inverse_transform_status(v) if pd.notna(v) else '-'
                                    for v in enc
                                ]
                            elif actual_label_col == 'StatusMutu_Encoded':
                                result_df['Kelas Aktual'] = [
                                    inverse_transform_status(v) if pd.notna(v) else '-'
                                    for v in df_batch[actual_label_col]
                                ]
                            else:
                                result_df['Kelas Aktual'] = df_batch[actual_label_col].fillna('-')
                        else:
                            st.info("📌 Mencari kelas aktual dari dataset...")
                            kelas_list, match_count = [], 0
                            for _, row in X_batch.iterrows():
                                ac = find_actual_class_from_raw(row, data, selected_features_only=True)
                                if ac is not None:
                                    kelas_list.append(inverse_transform_status(ac))
                                    match_count += 1
                                else:
                                    kelas_list.append('-')
                            result_df['Kelas Aktual'] = kelas_list
                            if match_count > 0:
                                st.success(f"✅ Ditemukan {match_count}/{len(X_batch)} data cocok")
                            else:
                                st.warning("⚠️ Tidak ada data yang cocok dengan dataset")

                        st.markdown("#### 📋 Hasil Klasifikasi")
                        st.dataframe(result_df, use_container_width=True, height=400)

                        csv = result_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            "💾 Download Hasil CSV", csv,
                            'hasil_klasifikasi.csv', 'text/csv',
                            use_container_width=True
                        )

        except Exception as e:
            st.error(f"Error: {e}")
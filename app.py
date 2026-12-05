import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="Prediksi Keberlanjutan Produk Obat",
    layout="wide"
)

# Custom CSS untuk mempercantik tampilan (Card Box, Tipografi, dan Spacing)
st.markdown("""
<style>
    /* Styling kartu statistik atas */
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #2563eb;
        border-radius: 10px;
        padding: 18px 20px;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.08);
    }
    .metric-card.accent-green {
        border-top-color: #10b981;
    }
    .metric-card.accent-indigo {
        border-top-color: #6366f1;
    }
    .metric-card.accent-amber {
        border-top-color: #f59e0b;
    }
    .metric-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 6px;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    .metric-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .metric-sub {
        font-size: 0.8rem;
        color: #94a3b8;
        margin-top: 4px;
    }
    /* Styling kotak metrik bagian prediksi & evaluasi */
    .sub-metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .sub-metric-card.active-box {
        border-left: 4px solid #10b981;
    }
    .sub-metric-card.discontinued-box {
        border-left: 4px solid #ef4444;
    }
    .sub-metric-card.eval-box {
        border-left: 4px solid #2563eb;
        padding: 12px 14px;
    }
    .sub-metric-label {
        font-size: 0.8rem;
        font-weight: 600;
        color: #64748b;
        margin-bottom: 4px;
    }
    .sub-metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    /* Header Banner */
    .header-box {
        background: linear-gradient(135deg, #f8fafc 0%, #eff6ff 100%);
        border: 1px solid #dbeafe;
        border-radius: 12px;
        padding: 24px 28px;
        margin-bottom: 20px;
    }
    .section-title {
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 1.45rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 14px;
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# 1. DEFINISI CLASS ALGORITMA HYBRID GAUSSIAN-CATEGORICAL NAIVE BAYES
# ==============================================================================
class HybridNaiveBayesObat:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes_ = None
        self.priors_ = {}
        self.num_stats_ = {}
        self.cat_probs_ = {}
        self.cat_unseen_ = {}
        self.num_col = 'price(₹)'
        self.cat_cols = ['type', 'pack_size_label', 'short_composition1']

    def fit(self, X, y):
        self.classes_ = np.sort(y.unique())
        n_samples = len(y)

        for c in self.classes_:
            X_c = X[y == c]
            n_c = len(X_c)
            
            # 1. Prior Probability (Log)
            self.priors_[c] = np.log(n_c / n_samples)

            # 2. Statistik Gaussian untuk atribut numerik: price(₹)
            mean_val = X_c[self.num_col].mean()
            var_val = X_c[self.num_col].var() + 1e-9
            self.num_stats_[c] = {'mean': mean_val, 'var': var_val}

            # 3. Frekuensi Kategorikal dengan Laplace Smoothing (alpha = 1.0)
            self.cat_probs_[c] = {}
            self.cat_unseen_[c] = {}
            for col in self.cat_cols:
                V = X[col].nunique()
                counts = X_c[col].value_counts()
                
                probs = {}
                for val, count in counts.items():
                    probs[val] = np.log((count + self.alpha) / (n_c + self.alpha * V))
                
                self.cat_probs_[c][col] = probs
                self.cat_unseen_[c][col] = np.log(self.alpha / (n_c + self.alpha * V))

        return self

    def _gaussian_log_pdf(self, x, mean, var):
        return -0.5 * np.log(2 * np.pi * var) - ((x - mean) ** 2) / (2 * var)

    def predict_proba(self, X):
        log_posteriors = np.zeros((len(X), len(self.classes_)))

        for idx, c in enumerate(self.classes_):
            log_prob = np.full(len(X), self.priors_[c], dtype=float)

            mean = self.num_stats_[c]['mean']
            var = self.num_stats_[c]['var']
            log_prob += self._gaussian_log_pdf(X[self.num_col].values, mean, var)

            for col in self.cat_cols:
                col_map = self.cat_probs_[c][col]
                unseen_val = self.cat_unseen_[c][col]
                mapped_log_probs = X[col].map(col_map).fillna(unseen_val).values
                log_prob += mapped_log_probs

            log_posteriors[:, idx] = log_prob

        max_log = np.max(log_posteriors, axis=1, keepdims=True)
        exp_probs = np.exp(log_posteriors - max_log)
        probs = exp_probs / np.sum(exp_probs, axis=1, keepdims=True)
        return probs

    def predict(self, X):
        probs = self.predict_proba(X)
        return np.where(probs[:, 0] >= probs[:, 1], 0, 1)


# ==============================================================================
# 2. PEMUATAN DATA & PELATIHAN MODEL (@st.cache_resource)
# ==============================================================================
@st.cache_resource
def load_and_train_model():
    file_path = "A_Z_medicines_dataset_of_India.csv"
    if not os.path.exists(file_path):
        return None

    df = pd.read_csv(file_path)

    cols = ['price(₹)', 'type', 'pack_size_label', 'short_composition1', 'Is_discontinued']
    df = df[cols].copy()

    df['price(₹)'] = pd.to_numeric(df['price(₹)'], errors='coerce')
    df.dropna(inplace=True)
    df['Is_discontinued'] = df['Is_discontinued'].astype(int)

    for col in ['type', 'pack_size_label', 'short_composition1']:
        df[col] = df[col].astype(str).str.strip()

    X = df[['price(₹)', 'type', 'pack_size_label', 'short_composition1']]
    y = df['Is_discontinued']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = HybridNaiveBayesObat(alpha=1.0)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred) * 100,
        'precision': precision_score(y_test, y_pred, zero_division=0) * 100,
        'recall': recall_score(y_test, y_pred, zero_division=0) * 100,
        'cm': confusion_matrix(y_test, y_pred),
        'total_clean': len(df),
        'train_size': len(X_train),
        'test_size': len(X_test)
    }

    unique_options = {
        'type': sorted(df['type'].unique().tolist()),
        'pack_size_label': sorted(df['pack_size_label'].unique().tolist()),
        'short_composition1': sorted(df['short_composition1'].unique().tolist())
    }

    return model, metrics, unique_options


result = load_and_train_model()

if result is None:
    st.error(
        "**File dataset `A_Z_medicines_dataset_of_India.csv` tidak ditemukan.**\n\n"
        "Pastikan file CSV tersebut sudah diletakkan di direktori/folder yang sama dengan `app.py`, "
        "lalu muat ulang (refresh) halaman ini."
    )
    st.stop()

model, metrics, unique_options = result


# ==============================================================================
# BAGIAN A: HEADER & INFORMASI MODEL
# ==============================================================================
st.markdown(r"""
<div class="header-box">
    <div style="display:flex; align-items:center; gap:12px; margin-bottom:8px;">
        <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="m10.5 20.5 10-10a4.95 4.95 0 1 0-7-7l-10 10a4.95 4.95 0 1 0 7 7Z"/>
            <path d="m8.5 8.5 7 7"/>
        </svg>
        <h1 style="margin:0; color:#0f172a; font-size:1.85rem; line-height:1.2;">
            Simulasi Prediksi Status Keberlanjutan Produk Obat (Naive Bayes)
        </h1>
    </div>
    <p style="color:#334155; font-size:0.98rem; margin-bottom:12px;">
        Aplikasi simulasi interaktif (<i>what-if analysis</i>) menggunakan metode <b>Hybrid Gaussian-Categorical Naive Bayes</b> 
        untuk memprediksi apakah suatu produk obat akan tetap beredar (<b>Active</b>) atau dihentikan produksinya (<b>Discontinued</b>).
    </p>
    <ul style="color:#475569; font-size:0.92rem; margin-bottom:0; padding-left:20px;">
        <li><b>Fitur Numerik (<code>price(₹)</code>):</b> Dimodelkan dengan <i>Distribusi Normal (Gaussian)</i>.</li>
        <li><b>Fitur Kategorikal (<code>type</code>, <code>pack_size_label</code>, <code>short_composition1</code>):</b> Dimodelkan dengan <i>Frekuensi Kategorikal + Laplace Smoothing</i> (<b>&alpha; = 1.0</b>).</li>
    </ul>
</div>
""", unsafe_allow_html=True)

# 4 Kartu Statistik Berkotak Rapi
col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)

with col_stat1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Total Data Bersih</div>
        <div class="metric-value">{metrics['total_clean']:,}</div>
        <div class="metric-sub">baris dataset valid</div>
    </div>
    """, unsafe_allow_html=True)

with col_stat2:
    st.markdown(f"""
    <div class="metric-card accent-indigo">
        <div class="metric-label">Data Latih (80%)</div>
        <div class="metric-value">{metrics['train_size']:,}</div>
        <div class="metric-sub">baris pelatihan model</div>
    </div>
    """, unsafe_allow_html=True)

with col_stat3:
    st.markdown(f"""
    <div class="metric-card accent-amber">
        <div class="metric-label">Data Uji (20%)</div>
        <div class="metric-value">{metrics['test_size']:,}</div>
        <div class="metric-sub">baris pengujian validasi</div>
    </div>
    """, unsafe_allow_html=True)

with col_stat4:
    st.markdown(f"""
    <div class="metric-card accent-green">
        <div class="metric-label">Akurasi Model</div>
        <div class="metric-value">{metrics['accuracy']:.2f}%</div>
        <div class="metric-sub">performa pada data uji</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ==============================================================================
# BAGIAN B: FORM SIMULASI PREDIKSI OBAT BARU (INTERAKTIF)
# ==============================================================================
st.markdown("""
<div class="section-title">
    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/>
        <path d="M18.5 2.5a2.121 2.121 0 0 1 3 3L12 15l-4 1 1-4 9.5-9.5z"/>
    </svg>
    <span>Simulasi Prediksi Obat Baru</span>
</div>
""", unsafe_allow_html=True)

col_kiri, col_kanan = st.columns([1, 1.05], gap="large")

with col_kiri:
    with st.container(border=True):
        st.markdown("##### 1. Spesifikasi Produk Obat")
        input_price = st.number_input(
            "Harga Obat (₹)",
            min_value=0.0,
            value=150.0,
            step=10.0,
            format="%.2f"
        )
        input_type = st.selectbox(
            "Tipe Obat (type)",
            options=unique_options['type']
        )
        input_pack = st.selectbox(
            "Jenis Kemasan (pack_size_label)",
            options=unique_options['pack_size_label']
        )
        input_comp = st.selectbox(
            "Komposisi Zat Aktif (short_composition1) — Ketik untuk mencari",
            options=unique_options['short_composition1']
        )

        st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
        predict_btn = st.button("Prediksi Status Obat", type="primary", use_container_width=True)

with col_kanan:
    with st.container(border=True):
        st.markdown("##### 2. Hasil Prediksi & Probabilitas Posterior")
        
        input_df = pd.DataFrame([{
            'price(₹)': float(input_price),
            'type': input_type,
            'pack_size_label': input_pack,
            'short_composition1': input_comp
        }])

        proba = model.predict_proba(input_df)[0]
        p_active = proba[0]
        p_discontinued = proba[1]

        if p_active >= p_discontinued:
            st.success("**STATUS PREDIKSI: ACTIVE (0)** — Produk obat diprediksi tetap beredar di pasaran.")
        else:
            st.error("**STATUS PREDIKSI: DISCONTINUED (1)** — Produk obat berisiko tinggi dihentikan produksinya.")

        # Kotak Probabilitas ACTIVE (0) & DISCONTINUED (1)
        m1, m2 = st.columns(2)
        with m1:
            st.markdown(f"""
            <div class="sub-metric-card active-box">
                <div class="sub-metric-label">Probabilitas ACTIVE (0)</div>
                <div class="sub-metric-value">{p_active * 100:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div class="sub-metric-card discontinued-box">
                <div class="sub-metric-label">Probabilitas DISCONTINUED (1)</div>
                <div class="sub-metric-value">{p_discontinued * 100:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)

        # Grafik batang perbandingan probabilitas
        fig_bar, ax_bar = plt.subplots(figsize=(6, 2.3))
        fig_bar.patch.set_alpha(0.0)
        ax_bar.patch.set_alpha(0.0)
        
        labels = ['Discontinued (1)', 'Active (0)']
        values = [p_discontinued * 100, p_active * 100]
        colors = ['#ef4444', '#10b981']

        bars = ax_bar.barh(labels, values, color=colors, height=0.48)
        ax_bar.set_xlim(0, 118)
        ax_bar.set_xlabel("Probabilitas Posterior (%)", fontsize=9, color="#475569")
        ax_bar.set_title("Perbandingan Probabilitas Kelas", fontsize=10.5, fontweight='bold', color="#1e293b", pad=10)
        ax_bar.tick_params(colors="#334155", labelsize=9.5)
        ax_bar.spines['top'].set_visible(False)
        ax_bar.spines['right'].set_visible(False)
        ax_bar.spines['left'].set_color('#cbd5e1')
        ax_bar.spines['bottom'].set_color('#cbd5e1')

        for bar in bars:
            width = bar.get_width()
            ax_bar.text(
                width + 2,
                bar.get_y() + bar.get_height() / 2,
                f"{width:.2f}%",
                va='center',
                fontsize=9.5,
                fontweight='bold',
                color="#1e293b"
            )

        plt.tight_layout()
        st.pyplot(fig_bar)

st.markdown("<br>", unsafe_allow_html=True)


# ==============================================================================
# BAGIAN C: EVALUASI PERFORMA MODEL PADA DATASET
# ==============================================================================
st.markdown("""
<div class="section-title">
    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <rect width="8" height="4" x="8" y="2" rx="1" ry="1"/>
        <path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/>
        <path d="m9 14 2 2 4-4"/>
    </svg>
    <span>Evaluasi Performa Model pada Data Uji (20%)</span>
</div>
""", unsafe_allow_html=True)

eval_col1, eval_col2 = st.columns([1, 1.15], gap="large")

with eval_col1:
    with st.container(border=True):
        st.markdown(f"Hasil pengujian terhadap **{metrics['test_size']:,} baris** data uji (dengan `random_state=42`):")
        
        # Kotak Akurasi, Precision, & Recall
        em1, em2, em3 = st.columns(3)
        with em1:
            st.markdown(f"""
            <div class="sub-metric-card eval-box">
                <div class="sub-metric-label">Akurasi</div>
                <div class="sub-metric-value">{metrics['accuracy']:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with em2:
            st.markdown(f"""
            <div class="sub-metric-card eval-box">
                <div class="sub-metric-label">Precision</div>
                <div class="sub-metric-value">{metrics['precision']:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with em3:
            st.markdown(f"""
            <div class="sub-metric-card eval-box">
                <div class="sub-metric-label">Recall</div>
                <div class="sub-metric-value">{metrics['recall']:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)

        st.info(
            "**Catatan Evaluasi:**\n"
            "- **Akurasi:** Persentase total prediksi benar dari seluruh data uji.\n"
            "- **Precision:** Ketepatan model saat memprediksi obat berstatus *Discontinued*.\n"
            "- **Recall:** Kemampuan model mendeteksi seluruh obat yang sebenarnya *Discontinued*."
        )

with eval_col2:
    with st.container(border=True):
        fig_cm, ax_cm = plt.subplots(figsize=(5.8, 3.6))
        fig_cm.patch.set_alpha(0.0)
        
        sns.heatmap(
            metrics['cm'],
            annot=True,
            fmt=',d',
            cmap='Blues',
            cbar=True,
            annot_kws={"size": 12, "weight": "bold"},
            xticklabels=['Active (0)', 'Discontinued (1)'],
            yticklabels=['Active (0)', 'Discontinued (1)'],
            ax=ax_cm
        )
        ax_cm.set_title("Confusion Matrix (Data Uji 20%)", fontsize=11, fontweight='bold', color="#1e293b", pad=12)
        ax_cm.set_ylabel("Status Aktual", fontsize=10, fontweight='bold', color="#334155")
        ax_cm.set_xlabel("Status Prediksi", fontsize=10, fontweight='bold', color="#334155")
        ax_cm.tick_params(axis='y', rotation=0)
        
        plt.tight_layout()
        st.pyplot(fig_cm)
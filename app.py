"""
app.py — Loan Payback Predictor (Streamlit)
============================================
Cara menjalankan:
    streamlit run app.py

File yang dibutuhkan (satu folder dengan app.py):
    model.pkl         — XGBoost terlatih
    scaler.pkl        — RobustScaler
    feature_cols.pkl  — urutan 23 fitur
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px

# ─────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Payback Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Header ─────────────────────────────────────── */
.header-box {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 60%, #0f4c81 100%);
    padding: 2.4rem 2.5rem;
    border-radius: 18px;
    text-align: center;
    margin-bottom: 2rem;
    box-shadow: 0 10px 40px rgba(0,0,0,.35);
}
.header-box h1 { color: #f1f5f9; font-size: 2.4rem; margin: 0; letter-spacing: -.5px; }
.header-box p  { color: #94a3b8; font-size: 1rem; margin: .5rem 0 0; }
.hbadge {
    background: rgba(255,255,255,.12); color: #cbd5e1;
    font-size: .78rem; padding: .35rem 1rem;
    border-radius: 20px; display: inline-block;
    margin-top: .8rem; border: 1px solid rgba(255,255,255,.2);
    letter-spacing: .3px;
}

/* ── Section title ──────────────────────────────── */
.sec-title {
    font-size: .95rem; font-weight: 700; color: #1e293b;
    margin-bottom: .9rem; padding-bottom: .5rem;
    border-bottom: 2.5px solid #3b82f6;
}

/* ── Result cards ───────────────────────────────── */
.card-ok {
    background: linear-gradient(135deg, #d1fae5, #a7f3d0);
    border: 2px solid #10b981;
    border-radius: 18px; padding: 2.2rem;
    text-align: center;
}
.card-fail {
    background: linear-gradient(135deg, #fee2e2, #fecaca);
    border: 2px solid #ef4444;
    border-radius: 18px; padding: 2.2rem;
    text-align: center;
}
.card-icon  { font-size: 3.2rem; margin-bottom: .5rem; }
.card-title { font-size: 1.65rem; font-weight: 800; margin: 0; }
.card-sub   { font-size: .95rem; color: #475569; margin-top: .5rem; }

/* ── Metric boxes ───────────────────────────────── */
.mbox {
    background: #ffffff; border-radius: 12px;
    padding: 1.1rem 1rem; text-align: center;
    border: 1px solid #e2e8f0;
    box-shadow: 0 2px 12px rgba(0,0,0,.06);
}
.mbox-label { font-size: .78rem; color: #64748b; margin: 0; font-weight: 600; letter-spacing: .3px; }
.mbox-val   { font-size: 1.65rem; font-weight: 800; color: #1e293b; margin: 0; }

/* ── Divider ────────────────────────────────────── */
hr { border-color: #e2e8f0; margin: 1.5rem 0; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# KONSTANTA — identik dengan preprocessing di notebook
# Notebook pakai: pd.get_dummies(..., drop_first=True)
# Baseline yang dibuang: Female, Divorced, Employed, Business
# ─────────────────────────────────────────────────────────────────
GRADE_ORDER = [f"{g}{n}" for g in "ABCDEF" for n in range(1, 6)]

GRADE_MAP = {
    f"{g}{n}": i * 5 + j + 1
    for i, g in enumerate("ABCDEF")
    for j, n in enumerate(range(1, 6))
}

EDU_MAP = {
    "Other":       0,
    "High School": 1,
    "Bachelor's":  2,
    "Master's":    3,
    "PhD":         4,
}

GENDERS   = ["Female", "Male", "Other"]
MARITALS  = ["Divorced", "Married", "Single", "Widowed"]
EDUS      = ["High School", "Other", "Bachelor's", "Master's", "PhD"]
EMPSTATS  = ["Employed", "Retired", "Self-employed", "Student", "Unemployed"]
PURPOSES  = ["Business", "Car", "Debt consolidation", "Education",
             "Home", "Medical", "Other", "Vacation"]

MODEL_SCORES = {
    "Logistic Regression":    {"Accuracy": 0.8996, "F1": 0.9393, "Precision": 0.9081, "Recall": 0.9727, "ROC-AUC": 0.9100},
    "Decision Tree":          {"Accuracy": 0.9021, "F1": 0.9412, "Precision": 0.9046, "Recall": 0.9809, "ROC-AUC": 0.9115},
    "Random Forest":          {"Accuracy": 0.9018, "F1": 0.9414, "Precision": 0.8991, "Recall": 0.9879, "ROC-AUC": 0.9124},
    "Gaussian Naive Bayes":   {"Accuracy": 0.8786, "F1": 0.9243, "Precision": 0.9208, "Recall": 0.9279, "ROC-AUC": 0.8791},
    "Hist Gradient Boosting": {"Accuracy": 0.9035, "F1": 0.9421, "Precision": 0.9052, "Recall": 0.9821, "ROC-AUC": 0.9184},
    "XGBoost ✓":              {"Accuracy": 0.8655, "F1": 0.9131, "Precision": 0.9433, "Recall": 0.8848, "ROC-AUC": 0.9199},
}


# ─────────────────────────────────────────────────────────────────
# LOAD MODEL ARTIFACTS
# ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model     = joblib.load("model.pkl")
    scaler    = joblib.load("scaler.pkl")
    feat_cols = list(joblib.load("feature_cols.pkl"))
    return model, scaler, feat_cols

try:
    model, scaler, feat_cols = load_artifacts()
    model_ok = True
except FileNotFoundError:
    model_ok = False


# ─────────────────────────────────────────────────────────────────
# FUNGSI PREPROCESSING
# Harus identik dengan notebook Section 5
# ─────────────────────────────────────────────────────────────────
def preprocess(inp: dict) -> np.ndarray:
    row = {}

    # Numerik (langsung)
    row["annual_income"]        = inp["annual_income"]
    row["debt_to_income_ratio"] = inp["debt_to_income_ratio"]
    row["credit_score"]         = inp["credit_score"]
    row["loan_amount"]          = inp["loan_amount"]
    row["interest_rate"]        = inp["interest_rate"]

    # Ordinal encoding
    row["education_level"] = EDU_MAP[inp["education_level"]]
    row["grade_subgrade"]  = GRADE_MAP[inp["grade_subgrade"]]

    # One-hot gender (drop_first → baseline = Female)
    row["gender_Male"]  = int(inp["gender"] == "Male")
    row["gender_Other"] = int(inp["gender"] == "Other")

    # One-hot marital_status (drop_first → baseline = Divorced)
    row["marital_status_Married"] = int(inp["marital_status"] == "Married")
    row["marital_status_Single"]  = int(inp["marital_status"] == "Single")
    row["marital_status_Widowed"] = int(inp["marital_status"] == "Widowed")

    # One-hot employment_status (drop_first → baseline = Employed)
    row["employment_status_Retired"]        = int(inp["employment_status"] == "Retired")
    row["employment_status_Self-employed"]  = int(inp["employment_status"] == "Self-employed")
    row["employment_status_Student"]        = int(inp["employment_status"] == "Student")
    row["employment_status_Unemployed"]     = int(inp["employment_status"] == "Unemployed")

    # One-hot loan_purpose (drop_first → baseline = Business)
    row["loan_purpose_Car"]                = int(inp["loan_purpose"] == "Car")
    row["loan_purpose_Debt consolidation"] = int(inp["loan_purpose"] == "Debt consolidation")
    row["loan_purpose_Education"]          = int(inp["loan_purpose"] == "Education")
    row["loan_purpose_Home"]               = int(inp["loan_purpose"] == "Home")
    row["loan_purpose_Medical"]            = int(inp["loan_purpose"] == "Medical")
    row["loan_purpose_Other"]              = int(inp["loan_purpose"] == "Other")
    row["loan_purpose_Vacation"]           = int(inp["loan_purpose"] == "Vacation")

    # Susun sesuai urutan fitur saat training
    df = pd.DataFrame([row])[feat_cols]
    X  = scaler.transform(df.values)
    return X


# ─────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-box">
    <h1>🏦 Loan Payback Predictor</h1>
    <p>Prediksi apakah peminjam akan melunasi pinjaman menggunakan Machine Learning</p>
    <div class="hbadge">Model: XGBoost &nbsp;·&nbsp; ROC-AUC: 0.9199 &nbsp;·&nbsp; 593.994 data latih &nbsp;·&nbsp; 6 model dibandingkan</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
# PERINGATAN JIKA MODEL TIDAK ADA
# ─────────────────────────────────────────────────────────────────
if not model_ok:
    st.error(
        "**⚠️ File model tidak ditemukan!**\n\n"
        "Letakkan file berikut di folder yang **sama** dengan `app.py`:\n"
        "- `model.pkl`\n"
        "- `scaler.pkl`\n"
        "- `feature_cols.pkl`\n\n"
        "Download ketiga file tersebut dari Google Colab (Section 8 notebook)."
    )
    st.stop()

# ─────────────────────────────────────────────────────────────────
# FORM INPUT — 3 KOLOM
# ─────────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3, gap="medium")

with col1:
    st.markdown('<div class="sec-title">💰 Informasi Keuangan</div>', unsafe_allow_html=True)

    annual_income = st.number_input(
        "Annual Income (USD)",
        min_value=0.0, max_value=500_000.0,
        value=50_000.0, step=1_000.0, format="%.2f",
        help="Pendapatan tahunan peminjam dalam USD"
    )
    debt_to_income = st.number_input(
        "Debt-to-Income Ratio",
        min_value=0.0, max_value=5.0,
        value=0.15, step=0.01, format="%.3f",
        help="Rasio total utang dibagi pendapatan tahunan (0.0 – 5.0)"
    )
    credit_score = st.number_input(
        "Credit Score",
        min_value=300, max_value=850,
        value=700, step=1,
        help="Skor kredit: 300 (sangat buruk) hingga 850 (sempurna)"
    )

    # Indikator kredit score
    cs_pct = (credit_score - 300) / 550
    if credit_score >= 740:
        cs_cat, cs_color = "Excellent 🟢", "green"
    elif credit_score >= 670:
        cs_cat, cs_color = "Good 🟡", "orange"
    elif credit_score >= 580:
        cs_cat, cs_color = "Fair 🟠", "red"
    else:
        cs_cat, cs_color = "Poor 🔴", "red"
    st.caption(f"Kategori: :{cs_color}[**{cs_cat}**]")
    st.progress(cs_pct)

with col2:
    st.markdown('<div class="sec-title">👤 Profil Peminjam</div>', unsafe_allow_html=True)

    gender = st.selectbox(
        "Gender", GENDERS,
        help="Jenis kelamin peminjam"
    )
    marital_status = st.selectbox(
        "Marital Status", MARITALS,
        help="Status pernikahan peminjam"
    )
    education_level = st.selectbox(
        "Education Level", EDUS,
        help="Tingkat pendidikan tertinggi yang dicapai"
    )
    employment_status = st.selectbox(
        "Employment Status", EMPSTATS,
        help="Status pekerjaan saat ini"
    )

with col3:
    st.markdown('<div class="sec-title">📋 Detail Pinjaman</div>', unsafe_allow_html=True)

    loan_amount = st.number_input(
        "Loan Amount (USD)",
        min_value=0.0, max_value=200_000.0,
        value=10_000.0, step=500.0, format="%.2f",
        help="Total jumlah pinjaman yang diajukan"
    )
    interest_rate = st.number_input(
        "Interest Rate (%)",
        min_value=0.0, max_value=40.0,
        value=12.0, step=0.1, format="%.2f",
        help="Persentase bunga pinjaman per tahun"
    )
    grade_subgrade = st.selectbox(
        "Grade & Subgrade", GRADE_ORDER,
        index=GRADE_ORDER.index("C3"),
        help="Peringkat kualitas kredit: A1 (terbaik) hingga F5 (terburuk)"
    )
    loan_purpose = st.selectbox(
        "Loan Purpose", PURPOSES,
        help="Tujuan penggunaan pinjaman"
    )

st.markdown("---")

# ─────────────────────────────────────────────────────────────────
# TOMBOL PREDIKSI
# ─────────────────────────────────────────────────────────────────
_, btn_col, _ = st.columns([1.5, 2, 1.5])
with btn_col:
    predict_btn = st.button(
        "🔍  Prediksi Sekarang",
        type="primary",
        use_container_width=True
    )

# ─────────────────────────────────────────────────────────────────
# HASIL PREDIKSI
# ─────────────────────────────────────────────────────────────────
if predict_btn:
    inp = {
        "annual_income":        annual_income,
        "debt_to_income_ratio": debt_to_income,
        "credit_score":         credit_score,
        "loan_amount":          loan_amount,
        "interest_rate":        interest_rate,
        "education_level":      education_level,
        "grade_subgrade":       grade_subgrade,
        "gender":               gender,
        "marital_status":       marital_status,
        "employment_status":    employment_status,
        "loan_purpose":         loan_purpose,
    }

    with st.spinner("Menganalisis profil peminjam..."):
        X      = preprocess(inp)
        pred   = int(model.predict(X)[0])
        proba  = model.predict_proba(X)[0]
        p_ok   = float(proba[1])   # probabilitas LUNAS
        p_fail = float(proba[0])   # probabilitas GAGAL BAYAR

    st.markdown("## 📊 Hasil Prediksi")

    left, right = st.columns([1.3, 1], gap="large")

    # ── Kartu hasil ──────────────────────────────────────────────
    with left:
        if pred == 1:
            st.markdown(f"""
            <div class="card-ok">
                <div class="card-icon">✅</div>
                <p class="card-title" style="color:#065f46;">PINJAMAN AKAN DILUNASI</p>
                <p class="card-sub">Peminjam diprediksi mampu melunasi pinjaman tepat waktu</p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="card-fail">
                <div class="card-icon">❌</div>
                <p class="card-title" style="color:#7f1d1d;">RISIKO GAGAL BAYAR</p>
                <p class="card-sub">Peminjam diprediksi berisiko tidak melunasi pinjaman</p>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Gauge chart probabilitas
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=p_ok * 100,
            number={"suffix": "%", "font": {"size": 36, "color": "#1e293b"}},
            title={"text": "Probabilitas Lunas", "font": {"size": 14, "color": "#475569"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar":  {"color": "#10b981" if p_ok >= 0.5 else "#ef4444", "thickness": 0.3},
                "steps": [
                    {"range": [0,  40],  "color": "#fee2e2"},
                    {"range": [40, 60],  "color": "#fef9c3"},
                    {"range": [60, 100], "color": "#d1fae5"},
                ],
                "threshold": {
                    "line": {"color": "#1e293b", "width": 3},
                    "thickness": 0.8,
                    "value": 50
                }
            }
        ))
        fig_gauge.update_layout(
            height=240,
            margin=dict(t=40, b=10, l=30, r=30),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Progress bar
        st.markdown(f"🟢 &nbsp; **Lunas** &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; **{p_ok*100:.1f}%**")
        st.progress(p_ok)
        st.markdown(f"🔴 &nbsp; **Gagal Bayar** &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; **{p_fail*100:.1f}%**")
        st.progress(p_fail)

    # ── Tabel ringkasan input ─────────────────────────────────────
    with right:
        st.markdown("**📝 Ringkasan Data Input:**")
        summary_df = pd.DataFrame({
            "Fitur": [
                "Annual Income", "Debt-to-Income", "Credit Score",
                "Loan Amount", "Interest Rate", "Grade & Subgrade",
                "Education", "Employment", "Loan Purpose",
                "Gender", "Marital Status"
            ],
            "Nilai": [
                f"${annual_income:,.0f}",
                f"{debt_to_income:.3f}",
                f"{credit_score} ({cs_cat.split()[0]})",
                f"${loan_amount:,.0f}",
                f"{interest_rate:.2f}%",
                grade_subgrade,
                education_level,
                employment_status,
                loan_purpose,
                gender,
                marital_status,
            ]
        }).set_index("Fitur")
        st.dataframe(summary_df, use_container_width=True, height=420)

    # ── Metric boxes ──────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    risk_lbl   = "Rendah 🟢" if p_ok >= 0.75 else ("Sedang 🟡" if p_ok >= 0.5 else "Tinggi 🔴")
    risk_color = "#10b981"   if p_ok >= 0.75 else ("#f59e0b"   if p_ok >= 0.5 else "#ef4444")

    m1, m2, m3, m4 = st.columns(4)
    for col_m, lbl, val, color in [
        (m1, "Prediksi",       "✅ Lunas"  if pred == 1 else "❌ Gagal", "#1e293b"),
        (m2, "P(Lunas)",       f"{p_ok*100:.1f}%",                       "#10b981"),
        (m3, "P(Gagal Bayar)", f"{p_fail*100:.1f}%",                     "#ef4444"),
        (m4, "Tingkat Risiko", risk_lbl,                                  risk_color),
    ]:
        col_m.markdown(f"""
        <div class="mbox">
            <p class="mbox-label">{lbl}</p>
            <p class="mbox-val" style="color:{color}; font-size:1.3rem">{val}</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.info(
        "**📌 Catatan:** Prediksi dihasilkan oleh model XGBoost (ROC-AUC 0.9199). "
        "Hasil bersifat indikatif dan tidak menggantikan penilaian kredit profesional."
    )

# ─────────────────────────────────────────────────────────────────
# SIDEBAR — INFO MODEL & PERBANDINGAN
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 Informasi Model")

    st.markdown("""
**Algoritma Terpilih:** XGBoost Classifier  
**Dataset latih:** 593.994 data  
**Fitur:** 23 (setelah encoding)  
**Validasi:** 20% data (118.799 data)

---
**Performa Model Terpilih (XGBoost):**
""")

    metrics_xgb = MODEL_SCORES["XGBoost ✓"]
    for metric, val in metrics_xgb.items():
        bar_val = val
        color   = "#10b981" if metric == "ROC-AUC" else "#3b82f6"
        st.markdown(
            f"**{metric}:** `{val:.4f}`"
            + (" 🏆" if metric in ["ROC-AUC", "Precision"] else "")
        )

    st.markdown("---")
    st.markdown("### 🏅 Perbandingan 6 Model (ROC-AUC)")

    # Bar chart ROC-AUC semua model
    model_names = list(MODEL_SCORES.keys())
    auc_vals    = [v["ROC-AUC"] for v in MODEL_SCORES.values()]
    bar_colors  = ["#10b981" if n == "XGBoost ✓" else "#94a3b8" for n in model_names]

    fig_bar = go.Figure(go.Bar(
        x=auc_vals,
        y=model_names,
        orientation="h",
        marker_color=bar_colors,
        text=[f"{v:.4f}" for v in auc_vals],
        textposition="outside",
        textfont=dict(size=11),
    ))
    fig_bar.update_layout(
        height=280,
        margin=dict(t=10, b=10, l=10, r=50),
        xaxis=dict(range=[0.85, 0.94], showgrid=True, gridcolor="#f1f5f9"),
        yaxis=dict(autorange="reversed"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=11),
        showlegend=False,
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("---")
    st.markdown("### 📊 Semua Metrik Perbandingan")

    df_scores = pd.DataFrame(MODEL_SCORES).T.round(4)
    st.dataframe(
        df_scores.style.highlight_max(axis=0, color="#bbf7d0"),
        use_container_width=True,
        height=260,
    )

    st.markdown("---")
    st.markdown("""
**Kenapa XGBoost?**

Dataset ini tidak seimbang (80% lunas, 20% gagal bayar). Accuracy tinggi bisa menyesatkan — model yang selalu tebak "lunas" sudah dapat 80%.

**ROC-AUC** mengukur kemampuan model *membedakan* peminjam berisiko dari yang aman. XGBoost unggul di sini (0.9199) dan memiliki Precision tertinggi (0.9433).

---
**Cara Deploy:**
```bash
pip install -r requirements.txt
streamlit run app.py
```
""")

# ─────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#94a3b8; font-size:.82rem;'>"
    "🏦 Loan Payback Predictor &nbsp;·&nbsp; Final Project Machine Learning &nbsp;·&nbsp; "
    "Model: XGBoost &nbsp;·&nbsp; ROC-AUC: 0.9199 &nbsp;·&nbsp; 6 Model Dibandingkan"
    "</p>",
    unsafe_allow_html=True,
)

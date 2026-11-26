import streamlit as st
import pandas as pd
import numpy as np
import time
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve
)

# ==========================================
# 1. KONFIGURASI HALAMAN & CSS (TEMA BIRU)
# ==========================================
st.set_page_config(
    page_title="Prediksi Keselamatan Penumpang Titanic",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
div[data-testid="metric-container"] {
    background-color: #eff6ff;
    border: 1px solid #bfdbfe;
    border-left: 4px solid #2563eb;
    padding: 14px 18px;
    border-radius: 10px;
    box-shadow: 0 2px 4px rgba(37, 99, 235, 0.06);
}
div[data-testid="metric-container"] label,
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #1e3a8a !important;
}
.step-card {
    background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%);
    color: #ffffff !important;
    border: 1px solid #1d4ed8;
    border-radius: 10px;
    padding: 16px;
    height: 100%;
    box-shadow: 0 4px 6px rgba(30, 58, 138, 0.15);
}
.step-card b {
    color: #dbeafe !important;
    font-size: 16px;
}
.member-card {
    background-color: #eff6ff;
    color: #1e293b !important;
    border: 1px solid #bfdbfe;
    border-top: 4px solid #2563eb;
    border-radius: 10px;
    padding: 14px 16px;
    box-shadow: 0 2px 4px rgba(37, 99, 235, 0.06);
}
.member-card b {
    color: #1e3a8a !important;
    font-size: 15px;
}
.highlight-banner {
    background-color: #dbeafe;
    border: 1px solid #93c5fd;
    border-left: 5px solid #1d4ed8;
    color: #1e3a8a !important;
    padding: 12px 16px;
    border-radius: 8px;
    margin: 12px 0;
}
.info-banner {
    background-color: #eff6ff;
    border: 1px solid #bfdbfe;
    border-left: 5px solid #3b82f6;
    color: #1e40af !important;
    padding: 12px 16px;
    border-radius: 8px;
    margin: 12px 0;
}
.nav-section-title {
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #1e40af;
    margin-top: 12px;
    margin-bottom: 4px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. LOAD DATA & CACHING MODEL PIPELINE
# ==========================================
@st.cache_data
def load_raw_data():
    return pd.read_csv("titanic.csv")

@st.cache_resource
def train_all_models(df_raw):
    num_cols = ["Age", "SibSp", "Parch", "Fare"]
    cat_cols = ["Pclass", "Sex", "Embarked"]
    feature_cols = num_cols + cat_cols

    df_model = df_raw[feature_cols + ["Survived"]].copy()
    df_model["Pclass"] = df_model["Pclass"].astype(str)

    X = df_model[feature_cols]
    y = df_model["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    preprocess = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols)
    ])

    X_train_proc = preprocess.fit_transform(X_train)
    X_test_proc = preprocess.transform(X_test)
    feature_names = preprocess.get_feature_names_out()
    clean_feat_names = [f.replace("num__", "").replace("cat__", "") for f in feature_names]

    # PCA Analysis
    pca_full = PCA(random_state=42)
    X_train_pca_full = pca_full.fit_transform(X_train_proc)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_90 = int(np.argmax(cum_var >= 0.90) + 1)
    n_95 = int(np.argmax(cum_var >= 0.95) + 1)

    # 5 Model Klasifikasi
    models_def = {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=3, class_weight="balanced", random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42)
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results_test = {}
    results_cv = {}
    fitted_pipelines = {}

    for name, clf in models_def.items():
        pipe = Pipeline([("prep", preprocess), ("clf", clf)])
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        results_test[name] = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1-Score": f1_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_prob),
            "PR-AUC": average_precision_score(y_test, y_prob),
            "y_prob": y_prob,
            "y_pred": y_pred,
            "cm": confusion_matrix(y_test, y_pred)
        }

        cv_res = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring=["accuracy", "precision", "recall", "f1", "roc_auc"]
        )
        results_cv[name] = {
            "Accuracy": f"{cv_res['test_accuracy'].mean():.4f} ± {cv_res['test_accuracy'].std():.4f}",
            "Precision": f"{cv_res['test_precision'].mean():.4f} ± {cv_res['test_precision'].std():.4f}",
            "Recall": f"{cv_res['test_recall'].mean():.4f} ± {cv_res['test_recall'].std():.4f}",
            "F1": f"{cv_res['test_f1'].mean():.4f} ± {cv_res['test_f1'].std():.4f}",
            "ROC-AUC": f"{cv_res['test_roc_auc'].mean():.4f} ± {cv_res['test_roc_auc'].std():.4f}",
        }

    # Hyperparameter Tuning Ringkas
    tuning_rows = []
    rf_base = RandomForestClassifier(random_state=42, class_weight="balanced")
    rf_base.fit(X_train_proc, y_train)
    rf_base_prob = rf_base.predict_proba(X_test_proc)[:, 1]
    rf_base_pred = (rf_base_prob >= 0.5).astype(int)

    gs_rf = GridSearchCV(
        RandomForestClassifier(random_state=42, class_weight="balanced"),
        {"n_estimators": [100, 200], "max_depth": [5, 7], "min_samples_leaf": [2, 4]},
        cv=3, scoring="f1"
    )
    gs_rf.fit(X_train_proc, y_train)
    rf_best_prob = gs_rf.best_estimator_.predict_proba(X_test_proc)[:, 1]
    rf_best_pred = (rf_best_prob >= 0.5).astype(int)

    tuning_rows.append({
        "Model": "Random Forest",
        "F1 sebelum tuning": round(f1_score(y_test, rf_base_pred), 4),
        "F1 sesudah tuning": round(f1_score(y_test, rf_best_pred), 4),
        "AUC sebelum": round(roc_auc_score(y_test, rf_base_prob), 4),
        "AUC sesudah": round(roc_auc_score(y_test, rf_best_prob), 4),
        "Parameter terbaik": str(gs_rf.best_params_)
    })

    gb_base = GradientBoostingClassifier(random_state=42)
    gb_base.fit(X_train_proc, y_train)
    gb_base_prob = gb_base.predict_proba(X_test_proc)[:, 1]
    gb_base_pred = (gb_base_prob >= 0.5).astype(int)

    gs_gb = GridSearchCV(
        GradientBoostingClassifier(random_state=42),
        {"n_estimators": [100, 150], "learning_rate": [0.05, 0.1], "max_depth": [2, 3]},
        cv=3, scoring="f1"
    )
    gs_gb.fit(X_train_proc, y_train)
    gb_best_prob = gs_gb.best_estimator_.predict_proba(X_test_proc)[:, 1]
    gb_best_pred = (gb_best_prob >= 0.5).astype(int)

    tuning_rows.append({
        "Model": "Gradient Boosting",
        "F1 sebelum tuning": round(f1_score(y_test, gb_base_pred), 4),
        "F1 sesudah tuning": round(f1_score(y_test, gb_best_pred), 4),
        "AUC sebelum": round(roc_auc_score(y_test, gb_base_prob), 4),
        "AUC sesudah": round(roc_auc_score(y_test, gb_best_prob), 4),
        "Parameter terbaik": str(gs_gb.best_params_)
    })

    # Benchmark PCA Models
    pca_bench_rows = []
    pca_configs = [
        ("Tanpa PCA", None),
        ("PCA 90%", n_90),
        ("PCA 95%", n_95),
        ("PCA 2 komponen", 2)
    ]
    for label, n_comp in pca_configs:
        t0 = time.time()
        if n_comp is None:
            Xtr, Xte = X_train_proc, X_test_proc
            n_col = X_train_proc.shape[1]
        else:
            p_tmp = PCA(n_components=n_comp, random_state=42)
            Xtr = p_tmp.fit_transform(X_train_proc)
            Xte = p_tmp.transform(X_test_proc)
            n_col = n_comp
        clf_lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        clf_lr.fit(Xtr, y_train)
        t_train = time.time() - t0

        t1 = time.time()
        prob_lr = clf_lr.predict_proba(Xte)[:, 1]
        pred_lr = (prob_lr >= 0.5).astype(int)
        t_infer = time.time() - t1

        pca_bench_rows.append({
            "Praproses": label,
            "Kolom": n_col,
            "Train (s)": round(t_train, 4),
            "Infer (s)": round(t_infer, 4),
            "Akurasi": round(accuracy_score(y_test, pred_lr), 4),
            "F1 makro": round(f1_score(y_test, pred_lr, average="macro"), 4),
            "Recall selamat": round(recall_score(y_test, pred_lr), 4),
            "AUC uji": round(roc_auc_score(y_test, prob_lr), 4)
        })

    return {
        "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
        "X_train_proc": X_train_proc, "X_test_proc": X_test_proc,
        "feature_names": clean_feat_names,
        "pca_full": pca_full, "X_train_pca_full": X_train_pca_full,
        "cum_var": cum_var, "n_90": n_90, "n_95": n_95,
        "results_test": results_test, "results_cv": results_cv,
        "fitted_pipelines": fitted_pipelines,
        "tuning_df": pd.DataFrame(tuning_rows),
        "pca_bench_df": pd.DataFrame(pca_bench_rows),
        "num_cols": num_cols, "cat_cols": cat_cols
    }

df_raw = load_raw_data()
artifacts = train_all_models(df_raw)

# ==========================================
# 3. NAVIGASI SIDEBAR (100% STABIL & BISA DIKLIK)
# ==========================================
if "page" not in st.session_state:
    st.session_state.page = "🏠 Beranda"

menu_sections = {
    "Pengantar": [
        "🏠 Beranda",
        "📋 Tentang Dataset",
        "📊 Eksplorasi Data (EDA)"
    ],
    "Pengolahan & Model": [
        "⚙️ Preprocessing",
        "🧬 Reduksi Dimensi (PCA)",
        "🤖 Modelling & Evaluasi"
    ],
    "Penerapan": [
        "👤 Prediksi Satu Penumpang",
        "📄 Prediksi Massal (CSV)",
        "✅ Kesimpulan & Saran"
    ]
}

with st.sidebar:
    st.markdown("### 🚢 Titanic ML Project")
    for section_title, items in menu_sections.items():
        st.markdown(f'<div class="nav-section-title">{section_title}</div>', unsafe_allow_html=True)
        for item in items:
            is_active = (st.session_state.page == item)
            if st.button(
                item,
                key=f"btn_{item}",
                use_container_width=True,
                type="primary" if is_active else "secondary"
            ):
                st.session_state.page = item
                st.rerun()

    st.divider()
    st.caption("Tugas Machine Learning - Kelompok 6\nInformatika, Universitas Pamulang")

page = st.session_state.page

best_model_name = max(artifacts["results_test"], key=lambda k: artifacts["results_test"][k]["F1-Score"])
best_metrics = artifacts["results_test"][best_model_name]

# ==========================================
# HALAMAN 1: BERANDA
# ==========================================
if page == "🏠 Beranda":
    st.title("Prediksi Keselamatan Penumpang Titanic")
    st.caption("Implementasi Machine Learning berbasis web dengan Streamlit")
    st.write(
        "Website ini memaparkan seluruh tahapan proyek **prediksi keselamatan penumpang kapal RMS Titanic** "
        "pada dataset *Titanic Passenger Data*: mulai dari pengenalan data, eksplorasi, preprocessing, "
        "reduksi dimensi (PCA), perbandingan lima algoritma klasifikasi, hingga **prediksi langsung** yang bisa dicoba pengguna."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah penumpang", f"{len(df_raw):,}")
    c2.metric("Tingkat keselamatan", f"{df_raw['Survived'].mean()*100:.1f}%")
    c3.metric("Model terbaik (F1)", best_model_name)
    c4.metric("ROC-AUC model terbaik", f"{best_metrics['ROC-AUC']:.3f}")

    st.subheader("Alur pengerjaan")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown(
            '<div class="step-card"><b>1. Dataset</b><br><br>'
            f'Karakteristik data: {len(df_raw)} baris, {df_raw.shape[1]} kolom, klasifikasi biner.</div>',
            unsafe_allow_html=True
        )
    with s2:
        st.markdown(
            '<div class="step-card"><b>2. EDA & Preprocessing</b><br><br>'
            'Menangani data hilang (Age, Embarked), fitur berisiko leakage/ID, dan encoding.</div>',
            unsafe_allow_html=True
        )
    with s3:
        st.markdown(
            f'<div class="step-card"><b>3. Reduksi PCA</b><br><br>'
            f'{len(artifacts["feature_names"])} fitur dipadatkan menjadi {artifacts["n_90"]}-{artifacts["n_95"]} komponen tanpa penurunan kinerja berarti.</div>',
            unsafe_allow_html=True
        )
    with s4:
        st.markdown(
            '<div class="step-card"><b>4. Modelling</b><br><br>'
            'Lima algoritma dibandingkan, di-tuning, lalu dipakai untuk prediksi.</div>',
            unsafe_allow_html=True
        )

    st.divider()
    st.subheader("Anggota Kelompok 6")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            '<div class="member-card"><b>Reza Putra Ardiansyah</b><br>'
            '<span style="color:#475569;font-size:13px;">NIM 241011400506</span></div>',
            unsafe_allow_html=True
        )
    with m2:
        st.markdown(
            '<div class="member-card"><b>Pandega Setiawan</b><br>'
            '<span style="color:#475569;font-size:13px;">NIM 241011400467</span></div>',
            unsafe_allow_html=True
        )
    with m3:
        st.markdown(
            '<div class="member-card"><b>Hikmah Amalia</b><br>'
            '<span style="color:#475569;font-size:13px;">NIM 241011402045</span></div>',
            unsafe_allow_html=True
        )

    st.write("")
    st.markdown("Program Studi Teknik Informatika, Fakultas Ilmu Komputer, Universitas Pamulang")

    with st.expander("Mengapa memprediksi keselamatan penumpang Titanic penting?"):
        st.markdown("""
        * Analisis faktor historis seperti **kelas tiket (`Pclass`)**, **jenis kelamin (`Sex`)**, dan **usia (`Age`)** mengungkap pola prioritas evakuasi (*women and children first*).
        * Dengan pemodelan klasifikasi, kita dapat mengukur seberapa kuat pengaruh variabel sosial-ekonomi terhadap probabilitas bertahan hidup.
        * Karena kelas tidak sepenuhnya seimbang (38,4% selamat vs 61,6% tidak selamat), model dievaluasi tidak hanya dengan **Accuracy**, melainkan juga **Recall, F1-Score, dan ROC-AUC**.
        """)

# ==========================================
# HALAMAN 2: TENTANG DATASET
# ==========================================
elif page == "📋 Tentang Dataset":
    st.title("Tentang Dataset")
    st.caption("Sumber: Kaggle - Titanic: Machine Learning from Disaster (format CSV)")

    t1, t2, t3, t4 = st.tabs(["Ringkasan", "Kamus Kolom", "Lihat Data", "Kualitas Data"])

    with t1:
        n_surv = int(df_raw["Survived"].sum())
        n_not = int((df_raw["Survived"] == 0).sum())
        ratio = round(n_not / n_surv, 2)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Baris", f"{len(df_raw):,}")
        c2.metric("Kolom", f"{df_raw.shape[1]}")
        c3.metric("Penumpang selamat", f"{n_surv:,}")
        c4.metric("Rasio kelas", f"{ratio} : 1")

        st.markdown("""
        * **Jenis masalah:** klasifikasi biner (*supervised learning*)
        * **Target:** `Survived` (1 = selamat, 0 = tidak selamat)
        * **Tujuan:** memprediksi peluang keselamatan penumpang berdasarkan profil tiket dan demografi
        * **Catatan:** kelas sedikit tidak seimbang, jadi akurasi saja tidak cukup
        """)

        col_g1, col_g2 = st.columns(2)
        with col_g1:
            df_bar = pd.DataFrame({"Status": ["Tidak selamat", "Selamat"], "Jumlah": [n_not, n_surv]})
            fig_bar = px.bar(
                df_bar, x="Status", y="Jumlah", text="Jumlah",
                color="Status", color_discrete_map={"Tidak selamat": "#1e3a8a", "Selamat": "#3b82f6"},
                title="Jumlah penumpang"
            )
            fig_bar.update_traces(textposition="outside")
            fig_bar.update_layout(showlegend=False)
            st.plotly_chart(fig_bar, use_container_width=True)

        with col_g2:
            fig_pie = px.pie(
                df_bar, names="Status", values="Jumlah", hole=0.5,
                color="Status", color_discrete_map={"Tidak selamat": "#1e3a8a", "Selamat": "#3b82f6"},
                title="Proporsi"
            )
            fig_pie.update_traces(textinfo="percent")
            st.plotly_chart(fig_pie, use_container_width=True)

    with t2:
        kamus_data = [
            {"Kolom": "PassengerId", "Kelompok": "Identitas", "Keterangan": "ID unik setiap penumpang", "Tipe data": "int64"},
            {"Kolom": "Survived", "Kelompok": "Target", "Keterangan": "Status keselamatan (0 = Tidak, 1 = Selamat)", "Tipe data": "int64"},
            {"Kolom": "Pclass", "Kelompok": "Tiket", "Keterangan": "Kelas tiket penumpang (1 = First, 2 = Second, 3 = Third)", "Tipe data": "int64"},
            {"Kolom": "Name", "Kelompok": "Identitas", "Keterangan": "Nama lengkap penumpang beserta gelar", "Tipe data": "str"},
            {"Kolom": "Sex", "Kelompok": "Demografi", "Keterangan": "Jenis kelamin penumpang (male / female)", "Tipe data": "str"},
            {"Kolom": "Age", "Kelompok": "Demografi", "Keterangan": "Usia penumpang dalam tahun", "Tipe data": "float64"},
            {"Kolom": "SibSp", "Kelompok": "Keluarga", "Keterangan": "Jumlah saudara kandung atau pasangan di kapal", "Tipe data": "int64"},
            {"Kolom": "Parch", "Kelompok": "Keluarga", "Keterangan": "Jumlah orang tua atau anak di kapal", "Tipe data": "int64"},
            {"Kolom": "Ticket", "Kelompok": "Tiket", "Keterangan": "Nomor kode tiket", "Tipe data": "str"},
            {"Kolom": "Fare", "Kelompok": "Tiket", "Keterangan": "Tarif harga tiket penumpang", "Tipe data": "float64"},
            {"Kolom": "Cabin", "Kelompok": "Tiket", "Keterangan": "Nomor ruangan kabin penumpang", "Tipe data": "str"},
            {"Kolom": "Embarked", "Kelompok": "Perjalanan", "Keterangan": "Pelabuhan keberangkatan (C = Cherbourg, Q = Queenstown, S = Southampton)", "Tipe data": "str"},
        ]
        df_kamus = pd.DataFrame(kamus_data)
        selected_groups = st.multiselect(
            "Filter kelompok",
            options=df_kamus["Kelompok"].unique().tolist(),
            default=df_kamus["Kelompok"].unique().tolist()
        )
        st.dataframe(df_kamus[df_kamus["Kelompok"].isin(selected_groups)], use_container_width=True, hide_index=True)

    with t3:
        f_col1, f_col2 = st.columns([2, 1])
        with f_col1:
            pclass_filter = st.multiselect("Kelas tiket (Pclass)", [1, 2, 3], default=[1, 2, 3])
        with f_col2:
            status_filter = st.radio("Status", ["Semua", "Selamat", "Tidak selamat"], horizontal=True)

        df_view = df_raw[df_raw["Pclass"].isin(pclass_filter)]
        if status_filter == "Selamat":
            df_view = df_view[df_view["Survived"] == 1]
        elif status_filter == "Tidak selamat":
            df_view = df_view[df_view["Survived"] == 0]

        st.write(f"Menampilkan **{len(df_view):,}** baris")
        st.dataframe(df_view, use_container_width=True)
        st.download_button(
            "Download data terfilter (CSV)",
            data=df_view.to_csv(index=False).encode("utf-8"),
            file_name="titanic_filtered.csv",
            mime="text/csv"
        )

    with t4:
        st.subheader("Data hilang dan tipe data")
        q1, q2, q3 = st.columns(3)
        q1.metric("Age kosong", int(df_raw["Age"].isnull().sum()))
        q2.metric("Cabin kosong", int(df_raw["Cabin"].isnull().sum()))
        q3.metric("Embarked kosong", int(df_raw["Embarked"].isnull().sum()))

        st.subheader("Kolom yang tidak dipakai sebagai fitur")
        unused_df = pd.DataFrame([
            {"Kolom": "PassengerId", "Alasan dibuang": "Identitas", "Keterangan": "Nomor urut ID unik penumpang"},
            {"Kolom": "Name", "Alasan dibuang": "Identitas", "Keterangan": "Teks nama unik setiap individu"},
            {"Kolom": "Ticket", "Alasan dibuang": "Identitas", "Keterangan": "Kode tiket acak dengan kardinalitas tinggi"},
            {"Kolom": "Cabin", "Alasan dibuang": "Missing ekstrem", "Keterangan": "Lebih dari 77% baris bernilai kosong (NaN)"},
        ])
        st.dataframe(unused_df, use_container_width=True, hide_index=True)

        st.warning(
            "Kolom **Cabin** memiliki 687 nilai kosong dari 891 baris (77.1%), sedangkan **PassengerId, Name, dan Ticket** "
            "bersifat pengenal unik sehingga dibuang agar model tidak mengalami overfitting."
        )

# ==========================================
# HALAMAN 3: EKSPLORASI DATA (EDA)
# ==========================================
elif page == "📊 Eksplorasi Data (EDA)":
    st.title("Eksplorasi Data (EDA)")
    st.caption("Pola apa yang membedakan penumpang yang selamat dan tidak selamat?")

    with st.sidebar:
        st.divider()
        st.subheader("Filter EDA")
        eda_pclass = st.multiselect("Kelas tiket", [1, 2, 3], default=[1, 2, 3], key="eda_pclass")
        eda_age = st.slider("Rentang usia (tahun)", 0, 80, (0, 80), key="eda_age")

    df_eda = df_raw[
        (df_raw["Pclass"].isin(eda_pclass)) &
        (df_raw["Age"].fillna(df_raw["Age"].median()).between(eda_age[0], eda_age[1]))
    ]

    overall_surv = df_raw["Survived"].mean() * 100
    curr_surv = df_eda["Survived"].mean() * 100 if len(df_eda) > 0 else 0
    delta_surv = curr_surv - overall_surv

    m1, m2, m3 = st.columns(3)
    m1.metric("Penumpang terfilter", f"{len(df_eda):,}")
    m2.metric("Survival rate terfilter", f"{curr_surv:.1f}%", f"{delta_surv:+.1f} poin vs keseluruhan")
    m3.metric("Rata-rata tarif tiket", f"${df_eda['Fare'].mean():.2f}" if len(df_eda) > 0 else "$0.00")

    tab_eda1, tab_eda2, tab_eda3, tab_eda4 = st.tabs([
        "Distribusi Keselamatan", "Fitur Kategorikal", "Fitur Numerik", "Korelasi"
    ])

    with tab_eda1:
        c_e1, c_e2 = st.columns(2)
        n_s1 = int(df_eda["Survived"].sum())
        n_s0 = int((df_eda["Survived"] == 0).sum())
        df_s = pd.DataFrame({"Status": ["Tidak selamat", "Selamat"], "Jumlah": [n_s0, n_s1]})

        with c_e1:
            fig_eb = px.bar(
                df_s, x="Status", y="Jumlah", text="Jumlah", color="Status",
                color_discrete_map={"Tidak selamat": "#1e3a8a", "Selamat": "#3b82f6"},
                title="Jumlah penumpang"
            )
            fig_eb.update_traces(textposition="outside")
            fig_eb.update_layout(showlegend=False)
            st.plotly_chart(fig_eb, use_container_width=True)

        with c_e2:
            fig_ep = px.pie(
                df_s, names="Status", values="Jumlah", hole=0.5, color="Status",
                color_discrete_map={"Tidak selamat": "#1e3a8a", "Selamat": "#3b82f6"},
                title="Proporsi"
            )
            st.plotly_chart(fig_ep, use_container_width=True)

        st.markdown(
            '<div class="info-banner">Kelas tidak seimbang: model yang menebak semua penumpang \'tidak selamat\' '
            'sudah akurat ~61,6% tetapi recall kelas selamat-nya 0. Karena itu yang dipantau adalah Recall, F1, dan ROC-AUC.</div>',
            unsafe_allow_html=True
        )

    with tab_eda2:
        cat_choice = st.selectbox("Pilih fitur", ["Sex", "Pclass", "Embarked", "SibSp", "Parch"])
        grp = df_eda.groupby(cat_choice)["Survived"].agg(Jumlah="count", Selamat="sum").reset_index()
        grp["Survival_rate"] = (grp["Selamat"] / grp["Jumlah"] * 100).round(1)
        grp["Label"] = grp.apply(lambda r: f"{r['Survival_rate']}%<br>(n={int(r['Jumlah'])})", axis=1)

        fig_cat = px.bar(
            grp, x=cat_choice, y="Survival_rate", text="Label",
            title=f"Survival rate per {cat_choice}",
            labels={"Survival_rate": "Survival rate (%)"}
        )
        fig_cat.update_traces(marker_color="#2563eb", textposition="outside")
        fig_cat.add_hline(y=curr_surv, line_dash="dash", annotation_text=f"Rata-rata {curr_surv:.1f}%")
        fig_cat.update_layout(yaxis_range=[0, max(grp["Survival_rate"].max() * 1.2, 10)])
        st.plotly_chart(fig_cat, use_container_width=True)

        with st.expander("Lihat tabel angka"):
            st.dataframe(grp[[cat_choice, "Jumlah", "Selamat", "Survival_rate"]], use_container_width=True, hide_index=True)

    with tab_eda3:
        num_choice = st.radio("Pilih fitur numerik", ["Age", "Fare", "SibSp", "Parch"], horizontal=True)
        df_num_plot = df_eda.copy()
        df_num_plot["Status"] = df_num_plot["Survived"].map({0: "Tidak selamat", 1: "Selamat"})

        cn1, cn2 = st.columns(2)
        with cn1:
            fig_hist = px.histogram(
                df_num_plot, x=num_choice, color="Status", barmode="overlay",
                color_discrete_map={"Tidak selamat": "#1e3a8a", "Selamat": "#3b82f6"},
                title=f"Distribusi {num_choice}"
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        with cn2:
            fig_box = px.box(
                df_num_plot, x="Status", y=num_choice, color="Status",
                color_discrete_map={"Tidak selamat": "#1e3a8a", "Selamat": "#3b82f6"},
                title=f"{num_choice} menurut status keselamatan"
            )
            st.plotly_chart(fig_box, use_container_width=True)

    with tab_eda4:
        cc1, cc2 = st.columns([1.4, 1])
        with cc1:
            corr_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
            corr_mat = df_eda[corr_cols].corr().round(2)
            fig_corr = px.imshow(
                corr_mat, text_auto=True, color_continuous_scale="Blues", zmin=-1, zmax=1,
                title="Korelasi fitur numerik"
            )
            st.plotly_chart(fig_corr, use_container_width=True)
        with cc2:
            st.markdown("""
            **Cara membaca:** nilai mendekati 1 / -1 berarti hubungan kuat.
            * `Pclass` berkorelasi negatif dengan `Survived` (-0.34): penumpang Kelas 1 memiliki peluang selamat jauh lebih tinggi dibanding Kelas 3.
            * `Fare` berkorelasi positif dengan `Survived` (+0.26) dan negatif dengan `Pclass` (-0.55).
            """)

    with st.expander("Ringkasan temuan utama", expanded=True):
        st.markdown("""
        * **Jenis kelamin (`Sex`):** penumpang perempuan memiliki tingkat keselamatan **74.2%** vs laki-laki **18.9%**.
        * **Kelas tiket (`Pclass`):** Kelas 1 selamat **63.0%**, Kelas 2 **47.3%**, sedangkan Kelas 3 hanya **24.2%**.
        * **Pelabuhan (`Embarked`):** penumpang dari Cherbourg (`C`) memiliki rasio selamat **55.4%** dibanding Southampton (`S`) **33.7%**.
        * **Usia (`Age`):** anak-anak (< 10 tahun) memiliki tingkat keselamatan di atas rata-rata keseluruhan.
        """)

# ==========================================
# HALAMAN 4: PREPROCESSING
# ==========================================
elif page == "⚙️ Preprocessing":
    st.title("Preprocessing")
    st.caption("Menyiapkan data agar siap dilatih dan bebas dari kebocoran informasi (data leakage).")
    st.markdown("**Alur:** Cleaning → Pencegahan leakage → Split → Imputasi → Scaling → One-Hot Encoding")

    with st.expander("1. Data cleaning: Age & Embarked", expanded=True):
        c_p1, c_p2 = st.columns(2)
        c_p1.metric("Nilai kosong pada Age", int(df_raw["Age"].isnull().sum()))
        c_p2.metric("Nilai kosong pada Embarked", int(df_raw["Embarked"].isnull().sum()))
        st.write(
            "Kolom `Age` memiliki 177 nilai kosong (~19.9%) dan `Embarked` memiliki 2 nilai kosong. "
            "Nilai kosong pada `Age` diisi menggunakan **median data latih**, sedangkan `Embarked` diisi dengan **modus**."
        )
        st.dataframe(df_raw[df_raw["Age"].isnull()][["PassengerId", "Pclass", "Name", "Sex", "Age", "Fare", "Survived"]].head(8), use_container_width=True)

    with st.expander("2. Pencegahan data leakage & penghapusan fitur tidak informatif", expanded=True):
        st.write("Kolom identitas dan kardinalitas tinggi (`PassengerId`, `Name`, `Ticket`, `Cabin`) dibuang karena tidak mewakili pola umum.")
        st.write("Seluruh transformasi (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) dibungkus dalam `Pipeline` dan hanya di-`fit` pada data latih.")

    with st.expander("3. Train-test split", expanded=True):
        s_c1, s_c2, s_c3 = st.columns(3)
        s_c1.metric("Data latih", f"{len(artifacts['X_train']):,}")
        s_c2.metric("Data uji", f"{len(artifacts['X_test']):,}")
        s_c3.metric("Proporsi selamat", f"{artifacts['y_train'].mean()*100:.1f}% / {artifacts['y_test'].mean()*100:.1f}%")
        st.write("Pembagian **80:20** dengan `stratify=y` agar proporsi kelas selamat identik di data latih dan data uji.")

    with st.expander("4. Pipeline: imputasi, scaling, dan encoding", expanded=True):
        st.markdown(f"""
        * Fitur numerik (4): `Age`, `SibSp`, `Parch`, `Fare` → imputasi median → `StandardScaler`
        * Fitur kategorikal (3): `Pclass`, `Sex`, `Embarked` → imputasi modus → `OneHotEncoder`
        * Hasil: **7 kolom awal** menjadi **{len(artifacts['feature_names'])} kolom numerik**
        """)
        st.code("""
num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler())])
cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                     ("ohe", OneHotEncoder(handle_unknown="ignore"))])
preprocess = ColumnTransformer([("num", num_pipe, num_cols),
                                ("cat", cat_pipe, cat_cols)])
        """, language="python")

    with st.expander("5. Penanganan ketidakseimbangan kelas", expanded=True):
        st.write(
            "Rasio kelas 1.60 : 1. Penanganan: `stratify` saat split, `class_weight='balanced'` pada Logistic Regression, "
            "Decision Tree, dan Random Forest, serta evaluasi dengan Recall, F1, ROC-AUC, dan PR-AUC."
        )

# ==========================================
# HALAMAN 5: REDUKSI DIMENSI (PCA)
# ==========================================
elif page == "🧬 Reduksi Dimensi (PCA)":
    st.title("Reduksi Dimensi dengan PCA")
    st.caption("Pipeline bebas leakage: imputasi + scaling + one-hot → PCA → model. Semua fit hanya pada data latih.")

    tot_feat = len(artifacts["feature_names"])
    n90 = artifacts["n_90"]
    n95 = artifacts["n_95"]
    var_pc12 = (artifacts["pca_full"].explained_variance_ratio_[:2].sum()) * 100

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Fitur sebelum PCA", tot_feat)
    p2.metric("Komponen untuk 90% varians", n90, f"-{round((1 - n90/tot_feat)*100)}% dimensi")
    p3.metric("Komponen untuk 95% varians", n95, f"-{round((1 - n95/tot_feat)*100)}% dimensi")
    p4.metric("Varians PC1 + PC2", f"{var_pc12:.1f}%")

    tp1, tp2, tp3, tp4 = st.tabs(["Scree Plot", "Interpretasi Komponen", "Benchmark Model", "Kesimpulan PCA"])

    with tp1:
        k_sel = st.slider("Pilih jumlah komponen", 1, tot_feat, n95)
        var_kept = artifacts["cum_var"][k_sel - 1] * 100
        dim_red = round((1 - k_sel / tot_feat) * 100)

        sc1, sc2 = st.columns(2)
        sc1.metric("Varians yang dipertahankan", f"{var_kept:.1f}%")
        sc2.metric("Pengurangan dimensi", f"{dim_red}%")

        x_idx = np.arange(1, tot_feat + 1)
        fig_scree = go.Figure()
        fig_scree.add_trace(go.Bar(
            x=x_idx, y=artifacts["pca_full"].explained_variance_ratio_,
            name="Varians individual", marker_color="#93c5fd"
        ))
        fig_scree.add_trace(go.Scatter(
            x=x_idx, y=artifacts["cum_var"],
            mode="lines+markers", name="Kumulatif", line=dict(color="#1d4ed8", width=3)
        ))
        fig_scree.add_vline(x=n90, line_dash="dash", line_color="#2563eb", annotation_text=f"90% = {n90} komp.")
        fig_scree.add_vline(x=n95, line_dash="dot", line_color="#1e3a8a", annotation_text=f"95% = {n95} komp.")
        fig_scree.update_layout(
            title="Scree plot",
            xaxis_title="Komponen utama",
            yaxis_title="Explained variance ratio"
        )
        st.plotly_chart(fig_scree, use_container_width=True)

    with tp2:
        st.write("Fitur dengan *loading* terbesar menentukan makna tiap komponen.")
        loadings = pd.DataFrame(
            artifacts["pca_full"].components_.T,
            index=artifacts["feature_names"],
            columns=[f"PC{i+1}" for i in range(tot_feat)]
        )
        lc1, lc2, lc3 = st.columns(3)
        for idx, col_ui in enumerate([lc1, lc2, lc3]):
            pc_name = f"PC{idx+1}"
            ev_pct = artifacts["pca_full"].explained_variance_ratio_[idx] * 100
            with col_ui:
                st.markdown(f"**{pc_name}** ({ev_pct:.1f}%)")
                top_l = loadings[pc_name].reindex(loadings[pc_name].abs().sort_values(ascending=False).index).head(6)
                st.dataframe(top_l.round(3).to_frame("Loading"), use_container_width=True)

        df_pca2d = pd.DataFrame({
            "PC1": artifacts["X_train_pca_full"][:, 0],
            "PC2": artifacts["X_train_pca_full"][:, 1],
            "Status": artifacts["y_train"].map({0: "Tidak selamat", 1: "Selamat"}).values
        })
        fig_2d = px.scatter(
            df_pca2d, x="PC1", y="PC2", color="Status",
            color_discrete_map={"Tidak selamat": "#1e3a8a", "Selamat": "#38bdf8"},
            title=f"Proyeksi 2D (varians {var_pc12:.1f}%)",
            opacity=0.8
        )
        st.plotly_chart(fig_2d, use_container_width=True)

    with tp3:
        st.write("Perbandingan performa Logistic Regression pada variasi reduksi komponen PCA:")
        st.dataframe(artifacts["pca_bench_df"], use_container_width=True, hide_index=True)

        fig_b = px.bar(
            artifacts["pca_bench_df"], x="Praproses", y=["Akurasi", "F1 makro", "AUC uji"],
            barmode="group", title="Kinerja vs Reduksi Dimensi PCA",
            color_discrete_sequence=["#1e3a8a", "#2563eb", "#60a5fa"]
        )
        st.plotly_chart(fig_b, use_container_width=True)

    with tp4:
        st.markdown(f"""
        * **Reduksi dimensi:** {tot_feat} kolom (setelah one-hot) menjadi {n90} komponen (90% varians) atau {n95} komponen (95%).
        * **Kinerja:** PCA memampatkan dimensi hampir tanpa kehilangan kualitas AUC, tetapi **tidak meningkatkan akurasi** dibanding fitur asli.
        * **PCA 2 komponen** hanya layak untuk visualisasi sebaran kelas.
        """)
        st.markdown(
            '<div class="info-banner">Trade-off: komponen utama sulit dijelaskan ke pengguna awam. Karena itu model untuk halaman '
            'Prediksi memakai <b>fitur asli</b> agar input pengguna tetap bermakna dan hasilnya mudah dipertanggungjawabkan.</div>',
            unsafe_allow_html=True
        )

# ==========================================
# HALAMAN 6: MODELLING & EVALUASI
# ==========================================
elif page == "🤖 Modelling & Evaluasi":
    st.title("Modelling & Evaluasi")
    st.caption("Lima algoritma klasifikasi dibandingkan pada data uji (20%) dengan metrik evaluasi komprehensif.")

    with st.expander("Lima algoritma yang dipakai", expanded=True):
        algo_desc = pd.DataFrame([
            {"Algoritma": "Logistic Regression", "Alasan dipilih": "Baseline klasifikasi biner, mudah diinterpretasi"},
            {"Algoritma": "KNN", "Alasan dipilih": "Model berbasis jarak (non-parametrik)"},
            {"Algoritma": "Decision Tree", "Alasan dipilih": "Aturan keputusan yang mudah dijelaskan"},
            {"Algoritma": "Random Forest", "Alasan dipilih": "Ensemble bagging, stabil dan tahan overfitting"},
            {"Algoritma": "Gradient Boosting", "Alasan dipilih": "Ensemble boosting, umumnya akurat untuk data tabular"},
        ])
        st.dataframe(algo_desc, use_container_width=True, hide_index=True)

    st.markdown(
        f'<div class="highlight-banner">Model terbaik berdasarkan F1: <b>{best_model_name}</b> '
        f'(F1 {best_metrics["F1-Score"]:.3f}, Recall {best_metrics["Recall"]:.3f}, ROC-AUC {best_metrics["ROC-AUC"]:.3f}).</div>',
        unsafe_allow_html=True
    )

    tm1, tm2, tm3, tm4, tm5, tm6 = st.tabs([
        "Perbandingan", "Confusion Matrix", "Kurva ROC & PR",
        "Cross-validation", "Tuning & Threshold", "Fitur Penting"
    ])

    with tm1:
        comp_rows = []
        for m_name, res in artifacts["results_test"].items():
            comp_rows.append({
                "Model": m_name,
                "Accuracy": round(res["Accuracy"], 4),
                "Precision": round(res["Precision"], 4),
                "Recall": round(res["Recall"], 4),
                "F1-Score": round(res["F1-Score"], 4),
                "ROC-AUC": round(res["ROC-AUC"], 4),
                "PR-AUC": round(res["PR-AUC"], 4),
            })
        df_comp = pd.DataFrame(comp_rows)
        st.dataframe(df_comp, use_container_width=True, hide_index=True)

        df_melt = df_comp.melt(id_vars="Model", var_name="Metrik", value_name="Skor")
        fig_comp = px.bar(
            df_melt, x="Model", y="Skor", color="Metrik", barmode="group",
            title="Perbandingan metrik pada data uji",
            color_discrete_sequence=["#1e3a8a", "#1d4ed8", "#2563eb", "#3b82f6", "#60a5fa", "#93c5fd"]
        )
        fig_comp.update_layout(yaxis_range=[0, 1.05])
        st.plotly_chart(fig_comp, use_container_width=True)

    with tm2:
        sel_cm_model = st.selectbox("Pilih model", list(artifacts["results_test"].keys()), index=3)
        cm = artifacts["results_test"][sel_cm_model]["cm"]
        tn, fp, fn, tp = cm.ravel()

        cm_c1, cm_c2 = st.columns([1.2, 1])
        with cm_c1:
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Tidak selamat", "Selamat"],
                y=["Tidak selamat", "Selamat"],
                labels=dict(x="Prediksi", y="Aktual"),
                color_continuous_scale="Blues",
                title=sel_cm_model
            )
            st.plotly_chart(fig_cm, use_container_width=True)
        with cm_c2:
            st.metric("TP - selamat terdeteksi benar", int(tp))
            st.metric("FN - selamat yang terlewat", int(fn))
            st.metric("FP - tidak selamat salah ditandai", int(fp))
            st.metric("TN - tidak selamat terdeteksi benar", int(tn))

    with tm3:
        sel_roc_models = st.multiselect(
            "Model yang ditampilkan",
            list(artifacts["results_test"].keys()),
            default=list(artifacts["results_test"].keys())
        )
        rc1, rc2 = st.columns(2)
        with rc1:
            fig_roc = go.Figure()
            fig_roc.add_shape(type="line", line=dict(dash="dash", color="gray"), x0=0, x1=1, y0=0, y1=1)
            for m in sel_roc_models:
                fpr, tpr, _ = roc_curve(artifacts["y_test"], artifacts["results_test"][m]["y_prob"])
                auc_v = artifacts["results_test"][m]["ROC-AUC"]
                fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{m} (AUC {auc_v:.3f})"))
            fig_roc.update_layout(title="Kurva ROC", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
            st.plotly_chart(fig_roc, use_container_width=True)

        with rc2:
            fig_pr = go.Figure()
            for m in sel_roc_models:
                prec, rec, _ = precision_recall_curve(artifacts["y_test"], artifacts["results_test"][m]["y_prob"])
                ap_v = artifacts["results_test"][m]["PR-AUC"]
                fig_pr.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=f"{m} (AP {ap_v:.3f})"))
            fig_pr.update_layout(title="Kurva Precision-Recall", xaxis_title="Recall", yaxis_title="Precision")
            st.plotly_chart(fig_pr, use_container_width=True)

    with tm4:
        st.write("Stratified 5-Fold pada data latih, menampilkan rata-rata dan simpangan baku.")
        df_cv = pd.DataFrame.from_dict(artifacts["results_cv"], orient="index").reset_index().rename(columns={"index": "Model"})
        st.dataframe(df_cv, use_container_width=True, hide_index=True)

    with tm5:
        st.subheader("Hyperparameter tuning (GridSearchCV, skor F1)")
        st.dataframe(artifacts["tuning_df"], use_container_width=True, hide_index=True)

        st.subheader("Threshold tuning")
        sel_th_model = st.selectbox("Model", list(artifacts["results_test"].keys()), index=3, key="th_mod")
        y_prob_th = artifacts["results_test"][sel_th_model]["y_prob"]
        ths = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        th_rows = []
        for t in ths:
            yp = (y_prob_th >= t).astype(int)
            th_rows.append({
                "threshold": t,
                "precision": round(precision_score(artifacts["y_test"], yp, zero_division=0), 4),
                "recall": round(recall_score(artifacts["y_test"], yp, zero_division=0), 4),
                "f1": round(f1_score(artifacts["y_test"], yp, zero_division=0), 4)
            })
        df_th = pd.DataFrame(th_rows)
        th1, th2 = st.columns([1.2, 1])
        with th1:
            fig_th = px.line(
                df_th, x="threshold", y=["precision", "recall", "f1"], markers=True,
                title="Dampak threshold",
                color_discrete_sequence=["#1e3a8a", "#3b82f6", "#0ea5e9"]
            )
            st.plotly_chart(fig_th, use_container_width=True)
        with th2:
            st.dataframe(df_th, use_container_width=True, hide_index=True)

    with tm6:
        sel_fi_model = st.selectbox(
            "Model",
            ["Random Forest", "Gradient Boosting", "Decision Tree", "Logistic Regression"],
            key="fi_mod"
        )
        clf_obj = artifacts["fitted_pipelines"][sel_fi_model].named_steps["clf"]
        if hasattr(clf_obj, "feature_importances_"):
            imp_vals = clf_obj.feature_importances_
            subtitle = "Gini Importance"
        else:
            imp_vals = np.abs(clf_obj.coef_[0])
            subtitle = "|koefisien|"

        df_fi = pd.DataFrame({
            "Fitur": artifacts["feature_names"],
            "Tingkat kepentingan": imp_vals
        }).sort_values("Tingkat kepentingan", ascending=True)

        fig_fi = px.bar(
            df_fi, x="Tingkat kepentingan", y="Fitur", orientation="h",
            title=f"Fitur terpenting - {sel_fi_model} ({subtitle})"
        )
        fig_fi.update_traces(marker_color="#2563eb")
        st.plotly_chart(fig_fi, use_container_width=True)

# ==========================================
# HALAMAN 7: PREDIKSI SATU PENUMPANG
# ==========================================
elif page == "👤 Prediksi Satu Penumpang":
    st.title("Prediksi Keselamatan Satu Penumpang")
    st.caption("Pilih model, isi profil penumpang, lalu lihat probabilitas selamat dan analisisnya.")

    top_c1, top_c2 = st.columns(2)
    with top_c1:
        pred_model_name = st.selectbox("Model yang dipakai", list(artifacts["fitted_pipelines"].keys()), index=3)
    with top_c2:
        preset_profile = st.selectbox(
            "Profil awal",
            ["Isi manual", "Contoh: Penumpang Kelas 1 (Perempuan)", "Contoh: Penumpang Kelas 3 (Laki-laki)"]
        )

    if "Kelas 1" in preset_profile:
        def_pclass, def_sex, def_age, def_sibsp, def_parch, def_fare, def_emb = 1, "female", 29.0, 0, 0, 85.0, "C"
    elif "Kelas 3" in preset_profile:
        def_pclass, def_sex, def_age, def_sibsp, def_parch, def_fare, def_emb = 3, "male", 24.0, 0, 0, 8.0, "S"
    else:
        def_pclass, def_sex, def_age, def_sibsp, def_parch, def_fare, def_emb = 2, "female", 28.0, 0, 0, 20.0, "S"

    with st.form("single_pred_form"):
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            in_pclass = st.selectbox("Kelas Tiket (Pclass)", [1, 2, 3], index=[1, 2, 3].index(def_pclass))
            in_sex = st.selectbox("Jenis Kelamin (Sex)", ["female", "male"], index=["female", "male"].index(def_sex))
            in_emb = st.selectbox("Pelabuhan (Embarked)", ["S", "C", "Q"], index=["S", "C", "Q"].index(def_emb))
        with fc2:
            in_age = st.slider("Usia (Tahun)", 0, 80, int(def_age))
            in_sibsp = st.number_input("Saudara / Pasangan (SibSp)", 0, 8, def_sibsp)
        with fc3:
            in_parch = st.number_input("Orang Tua / Anak (Parch)", 0, 6, def_parch)
            in_fare = st.number_input("Tarif Tiket ($)", 0.0, 550.0, float(def_fare), step=1.0)

        threshold = st.slider("Threshold keselamatan", 0.10, 0.90, 0.50, 0.05)
        submitted = st.form_submit_button("Prediksi", type="primary")

    if submitted:
        input_df = pd.DataFrame([{
            "Age": float(in_age),
            "SibSp": int(in_sibsp),
            "Parch": int(in_parch),
            "Fare": float(in_fare),
            "Pclass": str(in_pclass),
            "Sex": in_sex,
            "Embarked": in_emb
        }])
        pipe = artifacts["fitted_pipelines"][pred_model_name]
        prob_surv = pipe.predict_proba(input_df)[0][1]
        pred_label = 1 if prob_surv >= threshold else 0

        st.divider()
        r_c1, r_c2 = st.columns(2)
        with r_c1:
            if pred_label == 1:
                st.success(f"### ✅ Hasil Prediksi: SELAMAT (Survived = 1)")
            else:
                st.error(f"### ❌ Hasil Prediksi: TIDAK SELAMAT (Survived = 0)")
            st.metric("Probabilitas Selamat", f"{prob_surv*100:.2f}%")
        with r_c2:
            st.info(
                f"**Ringkasan Profil:**\n"
                f"- Kelas Tiket: Kelas {in_pclass} | Jenis Kelamin: {in_sex}\n"
                f"- Usia: {in_age} tahun | Tarif: ${in_fare:.2f}\n"
                f"- Model: {pred_model_name} (Threshold {threshold:.2f})"
            )

# ==========================================
# HALAMAN 8: PREDIKSI MASSAL (CSV)
# ==========================================
elif page == "📄 Prediksi Massal (CSV)":
    st.title("Prediksi Massal (CSV)")
    st.caption("Unggah file CSV berisi data banyak penumpang, lalu unduh hasil prediksinya.")

    bc1, bc2 = st.columns(2)
    with bc1:
        batch_model_name = st.selectbox("Model", list(artifacts["fitted_pipelines"].keys()), index=3)
    with bc2:
        batch_thresh = st.slider("Threshold keselamatan", 0.10, 0.90, 0.50, 0.05)

    with st.expander("Kolom yang dibutuhkan", expanded=True):
        st.code("Pclass, Sex, Age, SibSp, Parch, Fare, Embarked")
        st.caption("Kolom lain (mis. PassengerId, Name) boleh ada dan akan dibawa ke hasil. Format sama dengan titanic.csv.")

    uploaded_file = st.file_uploader("Unggah file CSV", type=["csv"])
    use_sample = st.checkbox("Tidak punya file? Pakai 100 baris contoh dari dataset")

    df_batch = None
    if uploaded_file is not None:
        df_batch = pd.read_csv(uploaded_file)
    elif use_sample:
        df_batch = df_raw.head(100).copy()

    if df_batch is not None:
        req_cols = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
        missing_cols = [c for c in req_cols if c not in df_batch.columns]
        if missing_cols:
            st.error(f"Kolom berikut tidak ditemukan di file CSV: {missing_cols}")
        else:
            X_b = df_batch[req_cols].copy()
            X_b["Pclass"] = X_b["Pclass"].astype(str)
            pipe_b = artifacts["fitted_pipelines"][batch_model_name]
            probs_b = pipe_b.predict_proba(X_b)[:, 1]
            preds_b = (probs_b >= batch_thresh).astype(int)

            df_res = df_batch.copy()
            df_res["Probabilitas_Selamat"] = np.round(probs_b, 4)
            df_res["Prediksi_Survived"] = preds_b
            df_res["Status_Prediksi"] = np.where(preds_b == 1, "Selamat", "Tidak Selamat")

            st.success(f"Berhasil memprediksi **{len(df_res)}** baris penumpang!")
            st.dataframe(df_res.head(20), use_container_width=True)
            st.download_button(
                "📥 Download Hasil Prediksi (CSV)",
                data=df_res.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_titanic.csv",
                mime="text/csv"
            )
    else:
        st.markdown(
            '<div class="info-banner">Unggah file CSV atau centang contoh data untuk memulai.</div>',
            unsafe_allow_html=True
        )

# ==========================================
# HALAMAN 9: KESIMPULAN & SARAN
# ==========================================
elif page == "✅ Kesimpulan & Saran":
    st.title("Kesimpulan & Saran")

    st.subheader("Kesimpulan")
    st.markdown(f"""
    1. **Model terbaik** berdasarkan F1 adalah **{best_model_name}** dengan F1 **{best_metrics['F1-Score']:.3f}**, Recall **{best_metrics['Recall']:.3f}**, Precision **{best_metrics['Precision']:.3f}**, dan ROC-AUC **{best_metrics['ROC-AUC']:.3f}**.
    2. Akurasi saja tidak cukup karena distribusi kelas tidak sepenuhnya seimbang; **Recall** menunjukkan seberapa baik model menangkap penumpang yang benar-benar selamat.
    3. **PCA** mampu memadatkan {len(artifacts['feature_names'])} fitur menjadi {artifacts['n_90']}-{artifacts['n_95']} komponen (90–95% varians), namun tidak meningkatkan akurasi dan menyulitkan interpretasi fitur. Karena itu model prediksi memakai fitur asli.
    4. Fitur paling berpengaruh dalam prediksi keselamatan adalah **Jenis Kelamin (`Sex`)**, **Tarif Tiket (`Fare`)**, **Usia (`Age`)**, dan **Kelas Tiket (`Pclass`)**.
    5. Menurunkan *threshold* meningkatkan Recall tetapi menurunkan Precision, sehingga pemilihannya bergantung pada tujuan analisis.
    """)

    st.subheader("Perbandingan ringkas lima model")
    summary_rows = []
    for m_name, res in artifacts["results_test"].items():
        summary_rows.append({
            "Model": m_name,
            "Recall": round(res["Recall"], 3),
            "F1-Score": round(res["F1-Score"], 3),
            "ROC-AUC": round(res["ROC-AUC"], 3),
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    st.subheader("Saran & Implikasi Analisis")
    st.markdown("""
    * **Feature Engineering Lanjutan:** mengekstrak gelar (*Title*: Mr, Mrs, Miss, Master) dari kolom `Name` dan menggabungkan `SibSp + Parch` menjadi ukuran keluarga (`FamilySize`) dapat meningkatkan akurasi klasifikasi lebih jauh.
    * **Penanganan Missing Value:** imputasi usia (`Age`) berdasarkan kelompok gelar atau kelas tiket (`Pclass`) lebih presisi dibanding median global.
    * **Keseimbangan Kelas:** dapat diuji teknik *oversampling* seperti SMOTE pada data latih untuk membandingkan sensitivitas terhadap kelas minoritas.
    """)

    st.subheader("Keterbatasan")
    st.markdown("""
    * Dataset terbatas pada data manifest penumpang RMS Titanic (891 baris pada data latih) dengan banyak nilai kosong pada kolom `Cabin` dan `Age`.
    * Model memprediksi **probabilitas statistik berdasarkan pola historis**, bukan hubungan sebab-akibat mutlak.
    * Hasil metrik dapat sedikit berubah apabila pembagian data (*random state*) atau versi pustaka diubah.
    """)
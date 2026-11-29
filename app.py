"""
Dashboard Streamlit - Proyek 23
Seleksi Fitur Audio untuk Klasifikasi Perintah Embedded
Mata Kuliah Matematika 3 - D4 Teknik Elektronika

Alur: unggah/pilih audio -> validasi format & sampling -> preprocessing/segmentasi
      -> ekstraksi fitur (MFCC dkk.) -> seleksi fitur -> latih/uji SVM
      -> prediksi -> visualisasi & ekspor laporan

Jalankan:  streamlit run app.py
"""
import datetime
import io
import os
import pickle
import tempfile
import time
import zipfile
from functools import lru_cache
from math import gcd

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.fft import dct
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ----------------------------------------------------------------------------
# Konstanta
# ----------------------------------------------------------------------------
SR = 16000          # frekuensi sampling target (Hz)
N_SAMP = SR         # 1 detik per ucapan
FRAME = 400         # 25 ms
HOP = 160           # 10 ms
NFFT = 512
N_MELS = 26
N_MFCC = 13
DEFAULT_CLASSES = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
FEAT_NAMES = (
    [f"mfcc{i + 1}_mean" for i in range(N_MFCC)]
    + [f"mfcc{i + 1}_std" for i in range(N_MFCC)]
    + ["zcr_mean", "zcr_std", "rms_mean", "rms_std", "centroid_mean", "centroid_std"]
)

# ----------------------------------------------------------------------------
# Pemrosesan sinyal (implementasi manual: Sampling, DFT/FFT, filter mel, DCT)
# ----------------------------------------------------------------------------
def read_wav(src):
    """Baca WAV -> (sinyal float [-1,1] mono, sr asli, info)."""
    sr, data = wavfile.read(src)
    info = {
        "sr_asli": int(sr),
        "kanal": 1 if data.ndim == 1 else int(data.shape[1]),
        "dtype": str(data.dtype),
    }
    x = data.astype(np.float64)
    if data.dtype == np.int16:
        x /= 32768.0
    elif data.dtype == np.int32:
        x /= 2147483648.0
    elif data.dtype == np.uint8:
        x = (x - 128.0) / 128.0
    if x.ndim > 1:
        x = x.mean(axis=1)
    info["durasi_s"] = len(x) / sr
    info["puncak"] = float(np.max(np.abs(x))) if len(x) else 0.0
    return x, int(sr), info


def validate(info):
    """Daftar (level, pesan) hasil validasi format & sampling."""
    msgs = []
    if info["sr_asli"] != SR:
        msgs.append(("warning", f"Sampling {info['sr_asli']} Hz != {SR} Hz -> di-resample."))
    else:
        msgs.append(("success", f"Sampling {SR} Hz sesuai."))
    if info["kanal"] > 1:
        msgs.append(("warning", f"{info['kanal']} kanal -> dirata-ratakan menjadi mono."))
    if abs(info["durasi_s"] - 1.0) > 0.02:
        msgs.append(("warning", f"Durasi {info['durasi_s']:.2f} s -> dipotong/di-pad menjadi 1 s."))
    if info["puncak"] < 1e-4:
        msgs.append(("error", "Sinyal hampir senyap (amplitudo sangat kecil)."))
    if info["puncak"] >= 0.999:
        msgs.append(("warning", "Terindikasi clipping (puncak mendekati skala penuh)."))
    return msgs


def preprocess(x, sr):
    """Resample -> hilangkan DC offset -> segmentasi 1 s -> normalisasi puncak."""
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g)
    x = x - np.mean(x)
    if len(x) > N_SAMP:
        s = (len(x) - N_SAMP) // 2
        x = x[s:s + N_SAMP]
    else:
        pad = N_SAMP - len(x)
        x = np.pad(x, (pad // 2, pad - pad // 2))
    p = np.max(np.abs(x))
    return x / p if p > 0 else x


@lru_cache(maxsize=None)
def mel_filterbank():
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    pts = mel2hz(np.linspace(hz2mel(0), hz2mel(SR / 2), N_MELS + 2))
    bins = np.floor((NFFT + 1) * pts / SR).astype(int)
    fb = np.zeros((N_MELS, NFFT // 2 + 1))
    for m in range(1, N_MELS + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(l, c):
            fb[m - 1, k] = (k - l) / max(c - l, 1)
        for k in range(c, r):
            fb[m - 1, k] = (r - k) / max(r - c, 1)
    return fb


def analyze(x):
    """Ekstraksi fitur dari sinyal 1 detik. Return (vektor fitur, besaran antara)."""
    xp = np.append(x[0], x[1:] - 0.97 * x[:-1])                 # pre-emphasis
    n_fr = 1 + (len(xp) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n_fr)[:, None]
    fr = xp[idx]                                                # framing
    spec = np.abs(np.fft.rfft(fr * np.hamming(FRAME), NFFT, axis=1)) ** 2 / NFFT  # FFT
    mel = np.log(spec @ mel_filterbank().T + 1e-10)             # filterbank mel + log
    mf = dct(mel, type=2, norm="ortho", axis=1)[:, :N_MFCC]     # DCT -> MFCC
    zcr = np.mean(np.abs(np.diff(np.sign(fr), axis=1)), axis=1) / 2
    rms = np.sqrt(np.mean(fr ** 2, axis=1))
    freqs = np.fft.rfftfreq(NFFT, 1 / SR)
    cen = (spec * freqs).sum(1) / (spec.sum(1) + 1e-10)
    vec = np.concatenate([
        mf.mean(0), mf.std(0),
        [zcr.mean(), zcr.std(), rms.mean(), rms.std(), cen.mean(), cen.std()],
    ])
    return vec, {"spec": spec, "mfcc": mf, "mel": mel, "zcr": zcr, "rms": rms}


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
def _features_from_path(path):
    x, sr, _ = read_wav(path)
    return analyze(preprocess(x, sr))[0]


def _read_list(root, name):
    p = os.path.join(root, name)
    if os.path.exists(p):
        with open(p) as f:
            return {ln.strip().replace("\\", "/") for ln in f if ln.strip()}
    return None


@st.cache_data(show_spinner=False)
def build_from_folder(root, classes, n_train, n_test, seed):
    rng = np.random.default_rng(seed)
    test_set = _read_list(root, "testing_list.txt")  # split resmi Speech Commands bila ada
    X, y, split = [], [], []
    for c in classes:
        files = sorted(f for f in os.listdir(os.path.join(root, c)) if f.lower().endswith(".wav"))
        rng.shuffle(files)
        if test_set is not None:
            te = [f for f in files if f"{c}/{f}" in test_set]
            tr = [f for f in files if f"{c}/{f}" not in test_set]
        else:
            cut = int(0.8 * len(files))
            tr, te = files[:cut], files[cut:]
        for part, lst, lim in (("train", tr, n_train), ("test", te, n_test)):
            for f in lst[:lim]:
                try:
                    X.append(_features_from_path(os.path.join(root, c, f)))
                    y.append(c)
                    split.append(part)
                except Exception:
                    continue
    return {"X": np.array(X), "y": np.array(y), "split": np.array(split),
            "sumber": f"Speech Commands ({root})", "official_split": test_set is not None}


def build_synthetic(n_per_class, seed):
    rng = np.random.default_rng(seed)
    base = {"demo_a": (300, 900), "demo_b": (500, 1500), "demo_c": (800, 2200), "demo_d": (400, 2800)}
    t = np.arange(SR) / SR
    X, y, split = [], [], []
    for c, (f1, f2) in base.items():
        for i in range(n_per_class):
            a, b = f1 * (1 + 0.06 * rng.standard_normal()), f2 * (1 + 0.06 * rng.standard_normal())
            env = np.hanning(SR) ** 0.5
            sig = np.sin(2 * np.pi * a * t) * env + 0.6 * np.sin(2 * np.pi * b * t) * env[::-1]
            sig += 0.25 * rng.standard_normal(SR)
            X.append(analyze(preprocess(sig, SR))[0])
            y.append(c)
            split.append("train" if i < int(0.8 * n_per_class) else "test")
    return {"X": np.array(X), "y": np.array(y), "split": np.array(split),
            "sumber": "Data sintetis (hanya demo, BUKAN data uji sebenarnya)", "official_split": False}


# ----------------------------------------------------------------------------
# Seleksi fitur & model
# ----------------------------------------------------------------------------
def eta_squared(X, y):
    """Rasio korelasi (eta^2) tiap fitur terhadap label kelas: SSB / SST."""
    gm = X.mean(0)
    sst = ((X - gm) ** 2).sum(0) + 1e-12
    ssb = np.zeros(X.shape[1])
    for c in np.unique(y):
        m = X[y == c]
        ssb += len(m) * (m.mean(0) - gm) ** 2
    return ssb / sst


def rank_scores(X, y, method, seed):
    if method.startswith("Korelasi"):
        return eta_squared(X, y)
    if method.startswith("Mutual"):
        return mutual_info_classif(X, y, random_state=seed)
    rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1).fit(X, y)
    return rf.feature_importances_


def prune_redundant(order, corr, thr):
    chosen = []
    for i in order:
        if all(abs(corr[i, j]) < thr for j in chosen):
            chosen.append(i)
    return chosen


def make_pipe(kernel, C, gamma, proba):
    kw = {"probability": True} if proba else {}
    return make_pipeline(StandardScaler(), SVC(kernel=kernel, C=C, gamma=gamma, random_state=0, **kw))


def run_training(ds, cfg):
    tr = ds["split"] == "train"
    te = ~tr
    Xtr, Xte, ytr, yte = ds["X"][tr], ds["X"][te], ds["y"][tr], ds["y"][te]
    scores = rank_scores(Xtr, ytr, cfg["method"], cfg["seed"])
    order = list(np.argsort(-scores))
    if cfg["redund"]:
        corr = np.nan_to_num(np.corrcoef(Xtr.T))
        order = prune_redundant(order, corr, cfg["thr"])
    ks = sorted({k for k in [3, 5, 8, 10, 15, 20, 25, 32] if k < len(order)} | {len(order)})

    sweep = []
    for k in ks:
        idx = order[:k]
        pipe = make_pipe(cfg["kernel"], cfg["C"], cfg["gamma"], False)
        cv = cross_val_score(pipe, Xtr[:, idx], ytr, cv=3).mean()
        acc = pipe.fit(Xtr[:, idx], ytr).score(Xte[:, idx], yte)
        sweep.append({"k": k, "akurasi_cv": cv, "akurasi_uji": acc})
    sw = pd.DataFrame(sweep)
    best_cv = sw["akurasi_cv"].max()
    k_min = int(sw[sw["akurasi_cv"] >= best_cv - cfg["tol"]]["k"].min())
    k_final = cfg["k_manual"] if cfg["k_manual"] else k_min
    k_final = min(k_final, len(order))
    idx = order[:k_final]

    pipe = make_pipe(cfg["kernel"], cfg["C"], cfg["gamma"], True).fit(Xtr[:, idx], ytr)
    pred = pipe.predict(Xte[:, idx])
    classes = sorted(np.unique(ds["y"]))
    cm = confusion_matrix(yte, pred, labels=classes)
    rep = pd.DataFrame(classification_report(yte, pred, labels=classes, output_dict=True, zero_division=0)).T
    t0 = time.perf_counter()
    for _ in range(50):
        pipe.predict(Xte[:1, idx])
    ms = (time.perf_counter() - t0) / 50 * 1000
    return {
        "pipe": pipe, "idx": idx, "order": order, "scores": scores, "sweep": sw,
        "k_min": k_min, "k_final": k_final, "acc": float((pred == yte).mean()),
        "cm": cm, "classes": classes, "report": rep, "cfg": cfg,
        "n_sv": int(pipe[-1].n_support_.sum()), "size_kb": len(pickle.dumps(pipe)) / 1024,
        "ms": ms, "n_train": int(tr.sum()), "n_test": int(te.sum()),
    }


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------
def fig_waveform(x):
    fig, ax = plt.subplots(figsize=(6, 2.4))
    ax.plot(np.arange(len(x)) / SR, x, lw=0.7)
    ax.set(xlabel="Waktu (s)", ylabel="Amplitudo", title="Waveform (ternormalisasi)")
    fig.tight_layout()
    return fig


def fig_spectrum(x):
    X = np.abs(np.fft.rfft(x * np.hamming(len(x))))
    f = np.fft.rfftfreq(len(x), 1 / SR)
    fig, ax = plt.subplots(figsize=(6, 2.4))
    ax.plot(f, 20 * np.log10(X + 1e-9), lw=0.7)
    ax.set(xlabel="Frekuensi (Hz)", ylabel="Magnitudo (dB)", title="Spektrum FFT")
    fig.tight_layout()
    return fig


def fig_image(M, title, ylabel, extent):
    fig, ax = plt.subplots(figsize=(6, 2.8))
    im = ax.imshow(M, aspect="auto", origin="lower", extent=extent)
    ax.set(xlabel="Waktu (s)", ylabel=ylabel, title=title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig


def fig_cm(cm, classes):
    fig, ax = plt.subplots(figsize=(max(4, 0.6 * len(classes) + 2),) * 2)
    ax.imshow(cm, cmap="Blues")
    ax.set(xticks=range(len(classes)), yticks=range(len(classes)), xlabel="Prediksi", ylabel="Aktual",
           title="Confusion matrix")
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Seleksi Fitur Audio - Perintah Embedded", layout="wide")
st.title("Seleksi Fitur Audio untuk Klasifikasi Perintah Embedded")
st.caption("Matematika 3 - D4 Teknik Elektronika | Sampling/ADC, FFT, MFCC, seleksi fitur, SVM, evaluasi. "
           "Hasil berupa prototipe indikatif, bukan sertifikasi alat.")

ss = st.session_state
ss.setdefault("ds", None)
ss.setdefault("run", None)
ss.setdefault("history", [])

with st.sidebar:
    st.header("Pengaturan model")
    method = st.selectbox("Metode peringkat fitur", [
        "Korelasi (rasio korelasi eta^2)", "Mutual information", "Importance (Random Forest)"])
    redund = st.checkbox("Buang fitur redundan (korelasi antar-fitur)", value=True)
    thr = st.slider("Ambang |korelasi| antar-fitur", 0.5, 0.99, 0.9, 0.01, disabled=not redund)
    st.subheader("SVM")
    kernel = st.selectbox("Kernel", ["rbf", "linear", "poly"])
    C = st.select_slider("C", [0.1, 1, 10, 100], value=10)
    gamma = st.selectbox("Gamma (rbf/poly)", ["scale", "auto", 0.001, 0.01, 0.1])
    tol = st.slider("Toleransi akurasi untuk 'fitur minimum'", 0.0, 0.05, 0.01, 0.005)
    manual = st.checkbox("Tentukan jumlah fitur manual")
    k_manual = st.number_input("Jumlah fitur (k)", 1, len(FEAT_NAMES), 10) if manual else 0
    seed = st.number_input("Random seed", 0, 9999, 42)

cfg = {"method": method, "redund": redund, "thr": thr, "kernel": kernel, "C": C, "gamma": gamma,
       "tol": tol, "k_manual": int(k_manual), "seed": int(seed)}

tab1, tab2, tab3, tab4 = st.tabs(["1. Data", "2. Seleksi fitur & model", "3. Analisis & prediksi",
                                  "4. Histori & laporan"])

# ---------------------------- TAB 1: DATA ------------------------------------
with tab1:
    st.subheader("Sumber data")
    st.markdown("Gunakan subset kelas perintah (mis. yes/no/up/down/left/right/on/off/stop/go). "
                "Dataset: [Speech Commands](https://www.tensorflow.org/datasets/catalog/speech_commands). "
                "Cek lisensi dan split train/test sebelum dipakai. Label **hanya** dipakai untuk evaluasi, "
                "masukan utama tetap sinyal suara.")
    src = st.radio("Sumber", ["Folder lokal Speech Commands", "Unggah ZIP (folder per kelas)",
                              "Demo sintetis (tanpa dataset)"], horizontal=True)
    c1, c2 = st.columns(2)
    n_train = c1.number_input("Maks. data latih per kelas", 20, 3000, 150, 10)
    n_test = c2.number_input("Maks. data uji per kelas", 10, 1000, 40, 10)

    root = None
    if src.startswith("Folder"):
        root = st.text_input("Path folder (berisi subfolder per kelas)", "")
    elif src.startswith("Unggah"):
        z = st.file_uploader("ZIP berisi folder per kelas berisi .wav", type="zip")
        if z is not None:
            if ss.get("zip_name") != z.name:
                tmp = tempfile.mkdtemp()
                with zipfile.ZipFile(io.BytesIO(z.getvalue())) as zf:
                    zf.extractall(tmp)
                subs = [d for d in os.listdir(tmp) if os.path.isdir(os.path.join(tmp, d))]
                ss["zip_root"] = os.path.join(tmp, subs[0]) if len(subs) == 1 and not any(
                    f.endswith(".wav") for f in os.listdir(os.path.join(tmp, subs[0]))) and any(
                    os.path.isdir(os.path.join(tmp, subs[0], s)) for s in os.listdir(os.path.join(tmp, subs[0]))
                ) else tmp
                ss["zip_name"] = z.name
            root = ss.get("zip_root")

    if root is not None and os.path.isdir(root):
        avail = [d for d in sorted(os.listdir(root))
                 if os.path.isdir(os.path.join(root, d)) and not d.startswith("_")]
        chosen = st.multiselect("Kelas yang dipakai", avail, default=[c for c in DEFAULT_CLASSES if c in avail])
        missing = [c for c in DEFAULT_CLASSES if c not in avail]
        if missing:
            st.info(f"Kelas berikut tidak ada di folder: {', '.join(missing)}. "
                    "Bila dibutuhkan, tambahkan rekaman sendiri (lihat bawah).")
        if st.button("Muat & ekstraksi fitur", type="primary", disabled=len(chosen) < 2):
            with st.spinner("Membaca audio dan mengekstraksi fitur..."):
                ss["ds"] = build_from_folder(root, tuple(chosen), int(n_train), int(n_test), int(seed))
                ss["run"] = None
    elif src.startswith("Demo"):
        if st.button("Bangkitkan data demo", type="primary"):
            with st.spinner("Membangkitkan sinyal..."):
                ss["ds"] = build_synthetic(80, int(seed))
                ss["run"] = None
    elif root:
        st.error("Path folder tidak ditemukan.")

    ds = ss["ds"]
    if ds is not None:
        st.success(f"Dataset siap: {ds['sumber']}")
        df = pd.DataFrame({"kelas": ds["y"], "split": ds["split"]})
        st.dataframe(pd.crosstab(df["kelas"], df["split"]), use_container_width=True)
        if not ds.get("official_split"):
            st.caption("Split memakai pembagian acak 80/20 per kelas (testing_list.txt resmi tidak ditemukan).")

        st.subheader("Tambah rekaman sendiri (opsional)")
        lab = st.text_input("Label kelas rekaman")
        ups = st.file_uploader("WAV rekaman", type="wav", accept_multiple_files=True, key="extra")
        if st.button("Tambahkan ke dataset", disabled=not (lab and ups)):
            rng = np.random.default_rng(int(seed))
            newX, newy, news = [], [], []
            for u in ups:
                try:
                    x, sr, _ = read_wav(io.BytesIO(u.getvalue()))
                    newX.append(analyze(preprocess(x, sr))[0])
                    newy.append(lab.strip())
                    news.append("train" if rng.random() < 0.8 else "test")
                except Exception as e:
                    st.warning(f"{u.name}: gagal dibaca ({e})")
            if newX:
                ds["X"] = np.vstack([ds["X"], newX])
                ds["y"] = np.concatenate([ds["y"], newy])
                ds["split"] = np.concatenate([ds["split"], news])
                ss["ds"], ss["run"] = ds, None
                st.rerun()

# ---------------------------- TAB 2: MODEL -----------------------------------
with tab2:
    ds = ss["ds"]
    if ds is None:
        st.info("Muat dataset di tab 1 terlebih dahulu.")
    elif (ds["split"] == "test").sum() == 0:
        st.error("Data uji kosong. Perbesar jumlah data atau cek split.")
    else:
        if st.button("Latih & evaluasi", type="primary"):
            with st.spinner("Menghitung peringkat fitur, sweep jumlah fitur, melatih SVM..."):
                ss["run"] = run_training(ds, dict(cfg))
        r = ss["run"]
        if r is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Akurasi uji", f"{r['acc'] * 100:.1f}%")
            m2.metric("Fitur dipakai (k)", f"{r['k_final']} dari {len(FEAT_NAMES)}")
            m3.metric("Fitur minimum (toleransi)", r["k_min"])
            m4.metric("Waktu inferensi", f"{r['ms']:.2f} ms")
            st.caption(f"Edge AI: ukuran model ~{r['size_kb']:.0f} KB, {r['n_sv']} support vector, "
                       f"latih {r['n_train']} / uji {r['n_test']} sampel (diukur di PC, bukan di MCU).")

            a, b = st.columns(2)
            with a:
                st.markdown("**Peringkat fitur** (metode: " + r["cfg"]["method"] + ")")
                top = r["order"][:15]
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.barh([FEAT_NAMES[i] for i in top][::-1], r["scores"][top][::-1])
                ax.set(xlabel="Skor")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            with b:
                st.markdown("**Akurasi vs jumlah fitur**")
                sw = r["sweep"]
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.plot(sw["k"], sw["akurasi_cv"], "o-", label="CV 3-fold (latih)")
                ax.plot(sw["k"], sw["akurasi_uji"], "s--", label="Uji")
                ax.axvline(r["k_min"], color="gray", ls=":", label=f"k minimum = {r['k_min']}")
                ax.set(xlabel="Jumlah fitur (k)", ylabel="Akurasi")
                ax.legend()
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            st.dataframe(sw.style.format({"akurasi_cv": "{:.3f}", "akurasi_uji": "{:.3f}"}),
                         use_container_width=True)

            st.markdown("**Fitur terpilih:** " + ", ".join(FEAT_NAMES[i] for i in r["idx"]))

            c, d = st.columns(2)
            with c:
                fig = fig_cm(r["cm"], r["classes"])
                st.pyplot(fig)
                plt.close(fig)
            with d:
                st.markdown("**Laporan per kelas**")
                st.dataframe(r["report"].round(3), use_container_width=True)

            st.subheader("Perbandingan parameter SVM")
            if st.button("Jalankan perbandingan (kernel x C)"):
                tr = ds["split"] == "train"
                Xtr, ytr = ds["X"][tr][:, r["idx"]], ds["y"][tr]
                Xte, yte = ds["X"][~tr][:, r["idx"]], ds["y"][~tr]
                rows = []
                with st.spinner("Membandingkan..."):
                    for kn in ["linear", "rbf", "poly"]:
                        for Cv in [0.1, 1, 10, 100]:
                            p = make_pipe(kn, Cv, "scale", False)
                            cv = cross_val_score(p, Xtr, ytr, cv=3).mean()
                            rows.append({"kernel": kn, "C": Cv, "akurasi_cv": cv,
                                         "akurasi_uji": p.fit(Xtr, ytr).score(Xte, yte)})
                ss["cmp"] = pd.DataFrame(rows).sort_values("akurasi_cv", ascending=False)
            if ss.get("cmp") is not None:
                st.dataframe(ss["cmp"].style.format({"akurasi_cv": "{:.3f}", "akurasi_uji": "{:.3f}"}),
                             use_container_width=True)

# ---------------------------- TAB 3: ANALISIS --------------------------------
with tab3:
    up = st.file_uploader("Unggah audio WAV", type="wav")
    if up is not None:
        try:
            x_raw, sr0, info = read_wav(io.BytesIO(up.getvalue()))
        except Exception as e:
            st.error(f"File WAV tidak valid: {e}")
            up = None
    if up is not None:
        st.audio(up.getvalue(), format="audio/wav")
        st.markdown("**Validasi format & sampling**")
        for lvl, msg in validate(info):
            getattr(st, lvl)(msg)
        x = preprocess(x_raw, sr0)
        vec, aux = analyze(x)

        a, b = st.columns(2)
        with a:
            fig = fig_waveform(x); st.pyplot(fig); plt.close(fig)
            fig = fig_image(10 * np.log10(aux["spec"].T + 1e-10), "Spektrogram (dB)", "Frekuensi (bin FFT)",
                            [0, 1, 0, SR / 2]); st.pyplot(fig); plt.close(fig)
        with b:
            fig = fig_spectrum(x); st.pyplot(fig); plt.close(fig)
            fig = fig_image(aux["mfcc"].T, "MFCC", "Koefisien", [0, 1, 1, N_MFCC]); st.pyplot(fig); plt.close(fig)

        with st.expander("Nilai fitur"):
            st.dataframe(pd.DataFrame({"fitur": FEAT_NAMES, "nilai": vec}), use_container_width=True)

        r = ss["run"]
        if r is None:
            st.info("Latih model di tab 2 untuk mendapatkan prediksi.")
        else:
            t0 = time.perf_counter()
            proba = r["pipe"].predict_proba(vec[r["idx"]][None, :])[0]
            ms = (time.perf_counter() - t0) * 1000
            classes = list(r["pipe"].classes_)
            pred = classes[int(np.argmax(proba))]
            st.success(f"Prediksi: **{pred}** (keyakinan {proba.max() * 100:.1f}%)")
            fig, ax = plt.subplots(figsize=(6, 2.6))
            ax.bar(classes, proba)
            ax.set(ylabel="Probabilitas", title="Probabilitas per kelas")
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            if st.button("Simpan ke histori"):
                ss["history"].append({
                    "waktu": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "file": up.name,
                    "sr_asli": info["sr_asli"], "durasi_s": round(info["durasi_s"], 2),
                    "prediksi": pred, "keyakinan": round(float(proba.max()), 3),
                    "k_fitur": r["k_final"], "inferensi_ms": round(ms, 2)})
                st.toast("Tersimpan")

# ---------------------------- TAB 4: LAPORAN ---------------------------------
with tab4:
    st.subheader("Histori pengujian")
    if ss["history"]:
        h = pd.DataFrame(ss["history"])
        st.dataframe(h, use_container_width=True)
        st.download_button("Unduh histori (CSV)", h.to_csv(index=False), "histori.csv", "text/csv")
    else:
        st.caption("Belum ada histori.")

    r = ss["run"]
    if r is not None:
        c = r["cfg"]
        md = f"""# Laporan Proyek 23 - Seleksi Fitur Audio untuk Klasifikasi Perintah Embedded
Dibuat: {datetime.datetime.now():%Y-%m-%d %H:%M}

## Data
- Sumber: {ss['ds']['sumber']}
- Kelas: {', '.join(r['classes'])}
- Latih/uji: {r['n_train']} / {r['n_test']}
- Preprocessing: resample {SR} Hz, hapus DC, segmen 1 s, normalisasi puncak, pre-emphasis 0.97

## Metode
- Fitur: MFCC ({N_MFCC} koef., frame {FRAME} sampel, hop {HOP}, FFT {NFFT}, {N_MELS} filter mel) + ZCR, RMS, spectral centroid (mean/std) = {len(FEAT_NAMES)} fitur
- Seleksi: {c['method']}; buang redundan: {c['redund']} (ambang {c['thr']})
- Model: SVM kernel {c['kernel']}, C={c['C']}, gamma={c['gamma']}

## Hasil
- Jumlah fitur dipakai: {r['k_final']} (minimum dalam toleransi {c['tol']}: {r['k_min']})
- Akurasi uji: {r['acc'] * 100:.1f}%
- Model: ~{r['size_kb']:.0f} KB, {r['n_sv']} support vector, inferensi ~{r['ms']:.2f} ms (PC)
- Fitur terpilih: {', '.join(FEAT_NAMES[i] for i in r['idx'])}

## Akurasi vs jumlah fitur
{r['sweep'].round(3).to_markdown(index=False)}

## Catatan
Prototipe indikatif, bukan sertifikasi alat. Label hanya dipakai untuk evaluasi.
"""
        st.download_button("Unduh laporan (Markdown)", md, "laporan_proyek23.md", "text/markdown")
        with st.expander("Pratinjau laporan"):
            st.markdown(md)
    else:
        st.caption("Latih model untuk membuat laporan.")

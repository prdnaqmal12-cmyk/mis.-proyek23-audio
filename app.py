"""
Dashboard Streamlit - Proyek 23
Seleksi Fitur Audio untuk Klasifikasi Perintah Embedded
Mata Kuliah Matematika 3 - D4 Teknik Elektronika

Alur: pilih/unggah audio WAV -> validasi format & sampling -> preprocessing/segmentasi
      -> ekstraksi fitur (MFCC, ZCR, RMS, centroid, DWT Haar) -> seleksi fitur
      -> latih/uji SVM -> prediksi (atau "Tidak terdeteksi" bila di luar kelas)
      -> visualisasi & ekspor laporan

Jalankan:  streamlit run app.py
Dataset  : Speech Commands (Warden, 2018, arXiv:1804.03209)
"""
import datetime
import io
import os
import pickle
import re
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
HERE = os.path.dirname(os.path.abspath(__file__))
SR = 16000          # frekuensi sampling target (Hz)
N_SAMP = SR         # 1 detik per ucapan
FRAME = 400         # 25 ms
HOP = 160           # 10 ms
NFFT = 512
N_MELS = 26
N_MFCC = 13
DWT_LEVELS = 5
UNKNOWN_LABEL = "Tidak terdeteksi"
MIN_PER_CLASS = 4   # minimal file WAV per kelas untuk unggahan manual
DEFAULT_CLASSES = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
DWT_NAMES = [f"dwt_d{i + 1}" for i in range(DWT_LEVELS)] + [f"dwt_a{DWT_LEVELS}"]
FEAT_NAMES = (
    [f"mfcc{i + 1}_mean" for i in range(N_MFCC)]
    + [f"mfcc{i + 1}_std" for i in range(N_MFCC)]
    + ["zcr_mean", "zcr_std", "rms_mean", "rms_std", "centroid_mean", "centroid_std"]
    + DWT_NAMES
)
METHODS = ["Korelasi (rasio korelasi eta^2)", "Mutual information", "Importance (Random Forest)"]


# ----------------------------------------------------------------------------
# Pemrosesan sinyal (implementasi manual: Sampling, DFT/FFT, filter mel, DCT, DWT)
# ----------------------------------------------------------------------------
def read_wav(src):
    """Baca WAV dengan validasi -> sinyal float mono dan metadata."""
    sr, data = wavfile.read(src)
    data = np.asarray(data)
    if not isinstance(sr, (int, np.integer)) or sr <= 0:
        raise ValueError("Sample rate WAV tidak valid.")
    if data.size == 0 or data.ndim not in (1, 2):
        raise ValueError("WAV kosong atau jumlah dimensinya tidak didukung.")
    if data.ndim == 2 and data.shape[1] < 1:
        raise ValueError("WAV tidak memiliki kanal audio.")
    dtype = data.dtype
    x = data.astype(np.float64)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        if dtype == np.uint8:
            x = (x - 128.0) / 128.0
        else:
            scale = float(max(abs(info.min), abs(info.max)))
            x /= scale
    elif np.issubdtype(dtype, np.floating):
        if not np.all(np.isfinite(x)):
            raise ValueError("WAV mengandung NaN atau infinity.")
        peak = float(np.max(np.abs(x))) if x.size else 0.0
        if peak > 1.5:
            raise ValueError("WAV float memiliki amplitudo di luar rentang normal [-1, 1].")
    else:
        raise ValueError(f"Tipe data WAV tidak didukung: {dtype}")
    kanal = 1 if x.ndim == 1 else int(x.shape[1])
    if x.ndim > 1:
        x = x.mean(axis=1)
    if not np.all(np.isfinite(x)):
        raise ValueError("Sinyal audio tidak valid.")
    info = {"sr_asli": int(sr), "kanal": kanal, "dtype": str(dtype),
            "durasi_s": len(x) / float(sr),
            "puncak": float(np.max(np.abs(x))) if len(x) else 0.0}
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
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if sr <= 0 or x.size == 0:
        raise ValueError("Audio kosong atau sample rate tidak valid.")
    if not np.all(np.isfinite(x)):
        raise ValueError("Audio mengandung nilai tidak valid (NaN/inf).")
    if sr != SR:
        g = gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g)
    if x.size == 0:
        raise ValueError("Audio kosong setelah resampling.")
    x = x - np.mean(x)
    if len(x) > N_SAMP:
        # potong 1 detik di sekitar energi terbesar
        e = np.convolve(x ** 2, np.ones(HOP * 10), mode="same")
        c = int(np.argmax(e))
        s = int(np.clip(c - N_SAMP // 2, 0, len(x) - N_SAMP))
        x = x[s:s + N_SAMP]
    else:
        pad = N_SAMP - len(x)
        x = np.pad(x, (pad // 2, pad - pad // 2))
    p = np.max(np.abs(x))
    return x / p if p > 0 else x


def quantize(x, bits):
    """Kuantisasi uniform signed dengan tepat 2**bits level pada [-1, 1]."""
    bits = int(bits)
    if not 1 <= bits <= 24:
        raise ValueError("Resolusi ADC harus 1 sampai 24 bit.")
    x = np.asarray(x, dtype=np.float64)
    levels = 2 ** bits - 1
    return (np.round((np.clip(x, -1.0, 1.0) + 1.0) * levels / 2.0)
            * 2.0 / levels - 1.0)


def add_noise(x, snr_db, rng):
    """Tambah white noise Gaussian dengan SNR tertentu, lalu normalisasi puncak."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("Sinyal untuk simulasi noise kosong/tidak valid.")
    p = np.mean(x ** 2)
    if p <= 1e-15:
        return x.copy()
    y = x + rng.standard_normal(len(x)) * np.sqrt(p / 10 ** (float(snr_db) / 10))
    return np.clip(y, -1.0, 1.0)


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


def haar_dwt_energies(x, levels=DWT_LEVELS):
    """DWT Haar bertingkat: log-energi rata-rata tiap pita detail + approksimasi akhir."""
    a = np.asarray(x, dtype=np.float64)
    out = []
    for _ in range(levels):
        if len(a) % 2:
            a = a[:-1]
        e, o = a[0::2], a[1::2]
        d = (e - o) / np.sqrt(2)
        a = (e + o) / np.sqrt(2)
        out.append(np.log10(np.mean(d ** 2) + 1e-10))
    out.append(np.log10(np.mean(a ** 2) + 1e-10))
    return out


def analyze(x):
    """Ekstraksi fitur dari sinyal 1 detik. Return (vektor fitur, besaran antara)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if x.size != N_SAMP or not np.all(np.isfinite(x)):
        raise ValueError(f"Ekstraksi fitur membutuhkan tepat {N_SAMP} sampel valid.")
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
    dwt = haar_dwt_energies(x)
    vec = np.concatenate([
        mf.mean(0), mf.std(0),
        [zcr.mean(), zcr.std(), rms.mean(), rms.std(), cen.mean(), cen.std()],
        dwt,
    ])
    return vec, {"spec": spec, "mfcc": mf, "mel": mel, "zcr": zcr, "rms": rms, "dwt": dwt}


def arti_fitur(nama):
    """Arti fisis singkat sebuah fitur (untuk interpretasi)."""
    if nama.startswith("mfcc"):
        i = int(nama.split("_")[0][4:])
        jenis = "variasi terhadap waktu (dinamika ucapan)" if nama.endswith("_std") else "nilai rata-rata"
        if i == 1:
            tema = "energi log keseluruhan"
        elif i <= 3:
            tema = "kemiringan/bentuk global spektrum (rasio energi frekuensi rendah vs tinggi)"
        elif i <= 8:
            tema = "posisi formant (resonansi saluran suara, pembeda vokal)"
        else:
            tema = "detail halus spektrum"
        return f"MFCC ke-{i}: {tema}, {jenis}"
    if nama.startswith("zcr"):
        return "laju lintas nol: tinggi bila ada desis/frikatif (mis. bunyi 's', 'f')"
    if nama.startswith("rms"):
        return "energi/kekerasan suara"
    if nama.startswith("centroid"):
        return "pusat massa spektrum ('kecerahan' suara)"
    if nama.startswith("dwt_d"):
        n = int(nama[5:])
        lo, hi = SR / 2 ** (n + 1), SR / 2 ** n
        return f"energi DWT pita {lo:.0f}-{hi:.0f} Hz"
    if nama.startswith("dwt_a"):
        return f"energi DWT pita 0-{SR / 2 ** (DWT_LEVELS + 1):.0f} Hz"
    return nama


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
def normalize_root(p):
    items = [d for d in os.listdir(p)
             if os.path.isdir(os.path.join(p, d)) and not d.startswith(("_", "."))]
    wavs = [f for f in os.listdir(p) if f.lower().endswith(".wav")]
    if len(items) == 1 and not wavs:
        sub = os.path.join(p, items[0])
        if any(os.path.isdir(os.path.join(sub, s)) for s in os.listdir(sub)):
            return sub
    return p


def list_classes(root):
    out = []
    for d in sorted(os.listdir(root)):
        pd_ = os.path.join(root, d)
        if os.path.isdir(pd_) and not d.startswith(("_", ".")):
            if any(f.lower().endswith(".wav") for f in os.listdir(pd_)):
                out.append(d)
    return out


@st.cache_resource(show_spinner=False)
def extract_sample_zip(zip_path):
    tmp = tempfile.mkdtemp()
    with zipfile.ZipFile(zip_path) as zf:
        base = os.path.realpath(tmp)
        for member in zf.infolist():
            target = os.path.realpath(os.path.join(tmp, member.filename))
            if not (target == base or target.startswith(base + os.sep)):
                raise ValueError("ZIP berisi jalur file yang tidak aman.")
        zf.extractall(tmp)
    return normalize_root(tmp)


def sample_root():
    d = os.path.join(HERE, "data_sampel")
    if os.path.isdir(d):
        return normalize_root(d)
    z = os.path.join(HERE, "data_sampel.zip")
    if os.path.exists(z):
        return extract_sample_zip(z)
    return None


def _read_list(root, name):
    p = os.path.join(root, name)
    if os.path.exists(p):
        with open(p) as f:
            return {ln.strip().replace("\\", "/") for ln in f if ln.strip()}
    return None


def _proc_path(path):
    x, sr, _ = read_wav(path)
    return preprocess(x, sr)


@st.cache_data(show_spinner=False)
def build_from_folder(root, classes, n_train, n_test, seed):
    rng = np.random.default_rng(seed)
    test_set = _read_list(root, "testing_list.txt")  # split resmi Speech Commands bila ada
    X, y, split, raw = [], [], [], []
    for c in classes:
        class_dir = os.path.join(root, c)
        if not os.path.isdir(class_dir):
            continue
        files = sorted(f for f in os.listdir(class_dir) if f.lower().endswith(".wav"))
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
                    xx = _proc_path(os.path.join(root, c, f))
                    X.append(analyze(xx)[0])
                    y.append(c)
                    split.append(part)
                    if part == "test":
                        raw.append(xx.astype(np.float32))
                except Exception:
                    continue
    if not X:
        raise ValueError("Tidak ada WAV valid pada kelas yang dipilih. Periksa folder dan format file.")
    return {"X": np.asarray(X, dtype=np.float64), "y": np.asarray(y), "split": np.asarray(split),
            "raw_test": np.asarray(raw, dtype=np.float32).reshape((-1, N_SAMP)),
            "official_split": test_set is not None,
            "sumber": f"Speech Commands ({os.path.basename(root.rstrip(os.sep)) or root})"}


def label_from_filename(name):
    """Label dari awalan huruf nama file: 'yes_01.wav' -> 'yes', 'Left-3.wav' -> 'left'."""
    base = os.path.splitext(os.path.basename(name))[0].lower()
    m = re.match(r"[a-z]+", base)
    return m.group(0) if m else "tanpa_label"


def build_from_blobs(items, seed):
    """Bangun dataset dari file WAV unggahan. items = [(label, bytes)]; 80% latih, 20% uji per kelas."""
    rng = np.random.default_rng(seed)
    groups = {}
    for lab, b in items:
        groups.setdefault(lab, []).append(b)
    X, y, split, raw = [], [], [], []
    bad = 0
    for lab in sorted(groups):
        feats = []
        for b in groups[lab]:
            try:
                x, sr, _ = read_wav(io.BytesIO(b))
                xx = preprocess(x, sr)
                feats.append((analyze(xx)[0], xx.astype(np.float32)))
            except Exception:
                bad += 1
        n_te = max(1, int(round(0.2 * len(feats)))) if len(feats) >= 3 else 0
        for rank, i in enumerate(rng.permutation(len(feats))):
            part = "test" if rank < n_te else "train"
            X.append(feats[i][0])
            y.append(lab)
            split.append(part)
            if part == "test":
                raw.append(feats[i][1])
    ds = {"X": np.array(X), "y": np.array(y), "split": np.array(split),
          "raw_test": np.array(raw), "official_split": False,
          "sumber": "WAV unggahan pengguna"}
    return ds, bad


def build_synthetic(n_per_class, seed):
    rng = np.random.default_rng(seed)
    base = {"demo_a": (300, 900), "demo_b": (500, 1500), "demo_c": (800, 2200), "demo_d": (400, 2800)}
    t = np.arange(SR) / SR
    X, y, split, raw = [], [], [], []
    for c, (f1, f2) in base.items():
        for i in range(n_per_class):
            a, b = f1 * (1 + 0.06 * rng.standard_normal()), f2 * (1 + 0.06 * rng.standard_normal())
            env = np.hanning(SR) ** 0.5
            sig = np.sin(2 * np.pi * a * t) * env + 0.6 * np.sin(2 * np.pi * b * t) * env[::-1]
            sig += 0.25 * rng.standard_normal(SR)
            xx = preprocess(sig, SR)
            X.append(analyze(xx)[0])
            y.append(c)
            part = "train" if i < int(0.8 * n_per_class) else "test"
            split.append(part)
            if part == "test":
                raw.append(xx.astype(np.float32))
    return {"X": np.array(X), "y": np.array(y), "split": np.array(split), "raw_test": np.array(raw),
            "sumber": "Data sintetis (hanya demo, BUKAN data uji sebenarnya)", "official_split": False}


def add_recordings(ds, label, blobs, seed):
    """Tambahkan rekaman sendiri (list bytes WAV) ke dataset; 80% latih, 20% uji."""
    rng = np.random.default_rng(seed)
    newX, newy, news, newraw = [], [], [], []
    bad = 0
    for b in blobs:
        try:
            x, sr, _ = read_wav(io.BytesIO(b))
            xx = preprocess(x, sr)
            newX.append(analyze(xx)[0])
            newy.append(label)
            part = "train" if rng.random() < 0.8 else "test"
            news.append(part)
            if part == "test":
                newraw.append(xx.astype(np.float32))
        except Exception:
            bad += 1
    if newX:
        ds["X"] = np.vstack([ds["X"], newX])
        ds["y"] = np.concatenate([ds["y"], newy])
        ds["split"] = np.concatenate([ds["split"], news])
        if newraw:
            old = ds.get("raw_test")
            ds["raw_test"] = np.vstack([old, newraw]) if old is not None and len(old) else np.array(newraw)
    return ds, len(newX), bad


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


def compute_order(Xtr, ytr, method, redund, thr, seed):
    scores = rank_scores(Xtr, ytr, method, seed)
    order = list(np.argsort(-scores))
    if redund:
        corr = np.nan_to_num(np.corrcoef(Xtr.T))
        order = prune_redundant(order, corr, thr)
    return order, scores


def make_pipe(kernel, C, gamma, proba):
    kw = {"probability": True} if proba else {}
    return make_pipeline(StandardScaler(), SVC(kernel=kernel, C=C, gamma=gamma, random_state=0, **kw))


def n_folds(ytr):
    counts = pd.Series(ytr).value_counts()
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError("Setiap kelas pada data latih memerlukan minimal 2 sampel untuk validasi silang. Tambahkan rekaman atau pilih dataset lebih besar.")
    return int(min(3, counts.min()))


def k_grid(n):
    return sorted({k for k in [3, 5, 8, 10, 15, 20, 25, 30] if k < n} | {n})


def sweep_k(Xtr, ytr, Xte, yte, order, ks, kernel, C, gamma):
    rows = []
    cvn = n_folds(ytr)
    for k in ks:
        idx = order[:k]
        pipe = make_pipe(kernel, C, gamma, False)
        cvs = cross_val_score(pipe, Xtr[:, idx], ytr, cv=cvn)
        acc = pipe.fit(Xtr[:, idx], ytr).score(Xte[:, idx], yte)
        rows.append({"k": k, "akurasi_cv": cvs.mean(), "cv_std": cvs.std(), "akurasi_uji": acc})
    return pd.DataFrame(rows)


def fit_novelty(pipe, Xsel, y):
    """Pusat tiap kelas (ruang fitur terstandardisasi) dan batas jarak (persentil 95 data latih)."""
    Z = pipe[0].transform(Xsel)
    cents, thr = {}, {}
    for c in np.unique(y):
        zc = Z[y == c]
        mu = zc.mean(0)
        d = np.linalg.norm(zc - mu, axis=1)
        cents[c] = mu
        thr[c] = float(np.percentile(d, 95))
    return cents, thr


def run_training(ds, cfg):
    X = np.asarray(ds.get("X", []), dtype=np.float64)
    y = np.asarray(ds.get("y", []))
    split = np.asarray(ds.get("split", []))
    if X.ndim != 2 or len(X) == 0 or len(y) != len(X) or len(split) != len(X):
        raise ValueError("Dataset kosong atau struktur X/y/split tidak konsisten. Muat ulang dataset pada tab 1.")
    if X.shape[1] != len(FEAT_NAMES) or not np.all(np.isfinite(X)):
        raise ValueError("Matriks fitur tidak sesuai atau mengandung NaN/inf. Bangun ulang dataset.")
    tr = split == "train"
    te = split == "test"
    if tr.sum() == 0 or te.sum() == 0:
        raise ValueError("Data latih atau data uji kosong. Pastikan setiap kelas memiliki data latih dan uji.")
    if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
        raise ValueError("Data latih dan data uji masing-masing harus memiliki minimal dua kelas.")
    counts = pd.Series(y[tr]).value_counts()
    if counts.min() < 2:
        raise ValueError("Setiap kelas pada data latih harus memiliki minimal 2 sampel. Tambahkan data per kelas.")
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    order, scores = compute_order(Xtr, ytr, cfg["method"], cfg["redund"], cfg["thr"], cfg["seed"])
    ks = k_grid(len(order))
    sw = sweep_k(Xtr, ytr, Xte, yte, order, ks, cfg["kernel"], cfg["C"], cfg["gamma"])
    best_cv = sw["akurasi_cv"].max()
    k_min = int(sw[sw["akurasi_cv"] >= best_cv - cfg["tol"]]["k"].min())
    k_final = min(cfg["k_manual"] if cfg["k_manual"] else k_min, len(order))
    idx = order[:k_final]

    pipe = make_pipe(cfg["kernel"], cfg["C"], cfg["gamma"], True).fit(Xtr[:, idx], ytr)
    pred = pipe.predict(Xte[:, idx])
    classes = sorted(np.unique(ds["y"]))
    cm = confusion_matrix(yte, pred, labels=classes)
    rep = pd.DataFrame(classification_report(yte, pred, labels=classes, output_dict=True, zero_division=0)).T
    cents, dthr = fit_novelty(pipe, Xtr[:, idx], ytr)
    t0 = time.perf_counter()
    for _ in range(50):
        pipe.predict(Xte[:1, idx])
    ms = (time.perf_counter() - t0) / 50 * 1000
    return {
        "pipe": pipe, "idx": idx, "order": order, "scores": scores, "sweep": sw,
        "k_min": k_min, "k_final": k_final, "acc": float((pred == yte).mean()),
        "cm": cm, "classes": classes, "report": rep, "cfg": cfg,
        "cents": cents, "dist_thr": dthr,
        "n_sv": int(pipe[-1].n_support_.sum()), "size_kb": len(pickle.dumps(pipe)) / 1024,
        "ms": ms, "n_train": int(tr.sum()), "n_test": int(te.sum()),
    }


def decide(r, vec, conf_thr, dist_factor, puncak):
    """Prediksi satu vektor fitur dengan penolakan.

    Hasil dilabeli 'Tidak terdeteksi' bila sinyal senyap, keyakinan model rendah,
    atau fitur terlalu jauh dari pusat kelas tebakan (kemungkinan di luar kelas)."""
    xs = vec[r["idx"]][None, :]
    proba = r["pipe"].predict_proba(xs)[0]
    classes = list(r["pipe"].classes_)
    j = int(np.argmax(proba))
    pred = classes[j]
    z = r["pipe"][0].transform(xs)[0]
    dist = float(np.linalg.norm(z - r["cents"][pred]))
    lim = r["dist_thr"][pred] * dist_factor
    reasons = []
    if puncak < 1e-3:
        reasons.append("sinyal hampir senyap")
    if proba[j] < conf_thr:
        reasons.append(f"keyakinan {proba[j] * 100:.1f}% di bawah ambang {conf_thr * 100:.0f}%")
    if dist > lim:
        reasons.append(f"pola suara terlalu jauh dari kelas '{pred}' (jarak {dist:.1f} > batas {lim:.1f})")
    label = UNKNOWN_LABEL if reasons else pred
    return label, pred, proba, classes, dist, lim, reasons


def rejection_summary(ds, r, conf_thr, dist_factor, seed):
    """Ukur penolakan: (a) berapa data uji sah yang ikut ditolak, (b) berapa sinyal asing
    (white noise, nada murni, dengung) yang dilabeli 'Tidak terdeteksi'."""
    tr = ds["split"] == "train"
    Xte, yte = ds["X"][~tr][:, r["idx"]], ds["y"][~tr]
    proba = r["pipe"].predict_proba(Xte)
    Z = r["pipe"][0].transform(Xte)
    classes = np.array(r["pipe"].classes_)
    pred = classes[proba.argmax(1)]
    dist = np.array([np.linalg.norm(Z[i] - r["cents"][pred[i]]) for i in range(len(pred))])
    lim = np.array([r["dist_thr"][p] for p in pred]) * dist_factor
    rej = (proba.max(1) < conf_thr) | (dist > lim)
    acc_acc = float((pred[~rej] == yte[~rej]).mean()) if (~rej).any() else float("nan")

    rng = np.random.default_rng(seed)
    t = np.arange(SR) / SR
    unk = [rng.standard_normal(SR) for _ in range(20)]
    unk += [np.sin(2 * np.pi * f * t) for f in rng.uniform(200, 4000, 20)]
    unk += [np.sin(2 * np.pi * 50 * t) + 0.05 * rng.standard_normal(SR) for _ in range(20)]
    n_unk = 0
    for s in unk:
        v = analyze(preprocess(s, SR))[0]
        if decide(r, v, conf_thr, dist_factor, 1.0)[0] == UNKNOWN_LABEL:
            n_unk += 1
    return {"conf_thr": conf_thr, "dist_factor": dist_factor, "rate_test": float(rej.mean()),
            "acc_diterima": acc_acc, "unk_rate": n_unk / len(unk), "n_unk": len(unk)}


def compare_methods(ds, cfg):
    """Bandingkan 3 metode seleksi fitur pada beberapa nilai k."""
    tr = ds["split"] == "train"
    Xtr, Xte, ytr, yte = ds["X"][tr], ds["X"][~tr], ds["y"][tr], ds["y"][~tr]
    rows = []
    for m in METHODS:
        order, _ = compute_order(Xtr, ytr, m, cfg["redund"], cfg["thr"], cfg["seed"])
        ks = [k for k in [5, 10, 15, 20] if k <= len(order)]
        sw = sweep_k(Xtr, ytr, Xte, yte, order, ks, cfg["kernel"], cfg["C"], cfg["gamma"])
        for _, r in sw.iterrows():
            rows.append({"metode": m, "k": int(r["k"]), "akurasi_cv": r["akurasi_cv"],
                         "akurasi_uji": r["akurasi_uji"]})
    return pd.DataFrame(rows)


def compare_params(ds, r):
    tr = ds["split"] == "train"
    Xtr, ytr = ds["X"][tr][:, r["idx"]], ds["y"][tr]
    Xte, yte = ds["X"][~tr][:, r["idx"]], ds["y"][~tr]
    rows = []
    cvn = n_folds(ytr)
    for kn in ["linear", "rbf", "poly"]:
        for Cv in [0.1, 1, 10, 100]:
            p = make_pipe(kn, Cv, "scale", False)
            cv = cross_val_score(p, Xtr, ytr, cv=cvn).mean()
            rows.append({"kernel": kn, "C": Cv, "akurasi_cv": cv, "akurasi_uji": p.fit(Xtr, ytr).score(Xte, yte)})
    return pd.DataFrame(rows).sort_values("akurasi_cv", ascending=False)


def eval_raw(r, raw, yte, transform):
    feats = np.array([analyze(transform(x.astype(np.float64)))[0] for x in raw])
    pred = r["pipe"].predict(feats[:, r["idx"]])
    return float((pred == yte).mean())


def run_robustness(ds, r, seed):
    raw = ds["raw_test"]
    yte = ds["y"][ds["split"] == "test"]
    rng = np.random.default_rng(seed)
    clean = eval_raw(r, raw, yte, lambda x: x)
    bits = [{"bit_ADC": b, "akurasi": eval_raw(r, raw, yte, lambda x, b=b: quantize(x, b))}
            for b in [16, 12, 10, 8, 6, 4, 3]]
    snr = [{"SNR_dB": s, "akurasi": eval_raw(r, raw, yte, lambda x, s=s: add_noise(x, s, rng))}
           for s in [40, 30, 20, 10, 5, 0]]
    return {"clean": clean, "bits": pd.DataFrame(bits), "snr": pd.DataFrame(snr)}


def edge_estimate(r):
    k = len(r["idx"])
    sv = r["n_sv"]
    ncls = len(r["classes"])
    frames = 1 + (N_SAMP - FRAME) // HOP
    fft_ops = frames * NFFT * np.log2(NFFT)
    mel_mac = frames * (NFFT // 2 + 1) * N_MELS
    dct_mac = frames * N_MELS * N_MFCC
    svm_mac = sv * k
    param_f32 = (sv * k + sv * (ncls - 1) + 2 * k) * 4 / 1024
    rows = [
        ("Buffer audio 1 detik (int16)", f"{N_SAMP * 2 / 1024:.0f} KB RAM"),
        ("Vektor fitur terpilih", f"{k} fitur = {k * 4} B (float32) / {k} B (int8)"),
        ("Parameter SVM (support vector + koefisien + scaler)",
         f"~{param_f32:.1f} KB (float32) / ~{param_f32 / 4:.1f} KB (int8)"),
        ("Operasi FFT (perkiraan N log2 N per frame)", f"~{fft_ops / 1e6:.2f} juta operasi"),
        ("Filterbank mel + DCT", f"~{(mel_mac + dct_mac) / 1e6:.2f} juta MAC"),
        ("Inferensi SVM (n_SV x k)", f"~{svm_mac / 1e3:.1f} ribu MAC"),
    ]
    return pd.DataFrame(rows, columns=["Komponen", "Estimasi"])


def interpretasi(ds, r, rob):
    cls = r["classes"]
    n = len(cls)
    tot = len(FEAT_NAMES)
    L = []
    L.append(f"- Akurasi uji **{r['acc'] * 100:.1f}%** pada {n} kelas (tebakan acak sekitar {100 / n:.1f}%).")
    L.append(f"- Dari {tot} fitur, cukup **{r['k_min']} fitur** sudah berada dalam toleransi "
             f"{r['cfg']['tol'] * 100:.1f}% dari akurasi validasi silang terbaik. Model memakai {r['k_final']} fitur "
             f"(hemat {100 * (1 - r['k_final'] / tot):.0f}% fitur, berarti memori dan komputasi lebih kecil di perangkat embedded).")
    L.append("- Fitur terpenting dan artinya:")
    for i in r["idx"][:5]:
        L.append(f"    - `{FEAT_NAMES[i]}`: {arti_fitur(FEAT_NAMES[i])}")
    rep = r["report"].loc[cls]
    w = rep["f1-score"].idxmin()
    if rep["f1-score"].max() - rep["f1-score"].min() < 1e-9:
        L.append(f"- Semua kelas memiliki F1 yang sama ({rep['f1-score'].max():.2f}).")
    else:
        L.append(f"- Kelas paling sulit: **{w}** (F1 = {rep.loc[w, 'f1-score']:.2f}); kelas paling mudah: "
                 f"**{rep['f1-score'].idxmax()}** (F1 = {rep['f1-score'].max():.2f}).")
    cm = r["cm"].copy()
    np.fill_diagonal(cm, 0)
    if cm.max() > 0:
        i, j = np.unravel_index(cm.argmax(), cm.shape)
        L.append(f"- Kesalahan paling sering: ucapan **{cls[i]}** diprediksi **{cls[j]}** ({cm[i, j]} kali), "
                 "kemungkinan karena pola spektrum kedua kata mirip.")
    if rob:
        b = rob["bits"].sort_values("bit_ADC")
        ok = b[b["akurasi"] >= rob["clean"] - 0.02]
        if len(ok):
            L.append(f"- ADC: akurasi bertahan (selisih <= 2%) hingga serendah **{int(ok['bit_ADC'].min())} bit**.")
        s = rob["snr"].sort_values("SNR_dB")
        ok = s[s["akurasi"] >= rob["clean"] - 0.05]
        if len(ok):
            L.append(f"- Noise: akurasi turun tidak lebih dari 5% sampai SNR **{int(ok['SNR_dB'].min())} dB**; "
                     "di bawah itu model makin sering salah.")
        else:
            L.append("- Noise: akurasi turun lebih dari 5% bahkan pada SNR tertinggi yang diuji.")
    if "sintetis" in ds["sumber"].lower():
        L.append("- **Peringatan:** data yang dipakai sintetis (demo). Angka di atas tidak mewakili perintah suara nyata.")
    L.append("- Batasan: prototipe indikatif, bukan sertifikasi alat. Data uji terbatas dan satu kali pembagian "
             "latih/uji; hasil di perangkat nyata dapat berbeda (mikrofon, noise ruangan, pembicara baru).")
    return "\n".join(L)


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------
def show(fig):
    st.pyplot(fig)
    plt.close(fig)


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


def fig_dwt(dwt):
    fig, ax = plt.subplots(figsize=(6, 2.8))
    labels = [f"{SR / 2 ** (i + 2):.0f}-{SR / 2 ** (i + 1):.0f}" for i in range(DWT_LEVELS)]
    labels.append(f"0-{SR / 2 ** (DWT_LEVELS + 1):.0f}")
    ax.bar(labels, dwt)
    ax.set(xlabel="Pita frekuensi (Hz)", ylabel="log10 energi", title="Energi DWT Haar per pita")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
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


def build_report(ds, r, rob, cmp_m, cmp_p, rej):
    c = r["cfg"]
    md = f"""# Laporan Proyek 23 - Seleksi Fitur Audio untuk Klasifikasi Perintah Embedded
Matematika 3 - D4 Teknik Elektronika | Dibuat: {datetime.datetime.now():%Y-%m-%d %H:%M}

## 1. Data
- Sumber: {ds['sumber']} (Warden, 2018, arXiv:1804.03209)
- Kelas: {', '.join(r['classes'])}
- Latih / uji: {r['n_train']} / {r['n_test']}
- Preprocessing: resample {SR} Hz, hapus DC offset, segmen 1 s, normalisasi puncak, pre-emphasis 0.97

## 2. Metode
- Konsep Matematika 3: sampling/ADC dan kuantisasi, DFT/FFT, DWT Haar, fitur audio (MFCC, ZCR, RMS, centroid), seleksi fitur, klasifikasi SVM, evaluasi
- Fitur: MFCC {N_MFCC} koef. (frame {FRAME} sampel, hop {HOP}, FFT {NFFT}, {N_MELS} filter mel), ZCR, RMS, centroid, energi DWT {DWT_LEVELS} level = {len(FEAT_NAMES)} fitur
- Seleksi: {c['method']}; buang redundan: {c['redund']} (ambang {c['thr']})
- Model: SVM kernel {c['kernel']}, C={c['C']}, gamma={c['gamma']}

## 3. Hasil
- Jumlah fitur dipakai: {r['k_final']} (minimum dalam toleransi {c['tol']}: {r['k_min']})
- Akurasi uji: {r['acc'] * 100:.1f}%
- Fitur terpilih: {', '.join(FEAT_NAMES[i] for i in r['idx'])}

### Akurasi vs jumlah fitur
{r['sweep'].round(3).to_markdown(index=False)}

### Laporan per kelas
{r['report'].round(3).to_markdown()}

## 4. Relevansi elektronika (estimasi Edge AI, diukur di PC)
{edge_estimate(r).to_markdown(index=False)}
- Waktu inferensi model di PC: {r['ms']:.2f} ms
"""
    if rob:
        md += f"""
### Ketahanan terhadap ADC dan noise (akurasi bersih {rob['clean'] * 100:.1f}%)
{rob['bits'].round(3).to_markdown(index=False)}

{rob['snr'].round(3).to_markdown(index=False)}
"""
    if cmp_m is not None:
        md += f"\n## 5. Perbandingan metode seleksi fitur\n{cmp_m.round(3).to_markdown(index=False)}\n"
    if cmp_p is not None:
        md += f"\n## 6. Perbandingan parameter SVM\n{cmp_p.round(3).to_markdown(index=False)}\n"
    if rej:
        md += (f"\n## 7. Deteksi di luar kelas ('{UNKNOWN_LABEL}')\n"
               f"- Audio dilabeli '{UNKNOWN_LABEL}' bila sinyal senyap, keyakinan model < {rej['conf_thr'] * 100:.0f}%, "
               f"atau jarak fitur ke pusat kelas tebakan > {rej['dist_factor']:.1f} x batas persentil-95 data latih.\n"
               f"- Data uji sah yang ikut ditolak: {rej['rate_test'] * 100:.1f}%\n"
               f"- Akurasi pada data uji yang diterima: {rej['acc_diterima'] * 100:.1f}%\n"
               f"- Sinyal asing (noise putih, nada murni, dengung; n={rej['n_unk']}) yang terdeteksi sebagai "
               f"'{UNKNOWN_LABEL}': {rej['unk_rate'] * 100:.1f}%\n")
    md += f"\n## 8. Interpretasi\n{interpretasi(ds, r, rob)}\n"
    md += ("\n## Catatan\nPrototipe indikatif, bukan sertifikasi alat. Label hanya dipakai untuk evaluasi; "
           "masukan utama adalah sinyal suara.\n")
    return md


# ==== UI ====
st.set_page_config(page_title="Seleksi Fitur Audio - Perintah Embedded", layout="wide")
st.title("Seleksi Fitur Audio untuk Klasifikasi Perintah Embedded")
st.caption("Matematika 3 - D4 Teknik Elektronika | Sampling/ADC, FFT, DWT, MFCC, seleksi fitur, SVM, evaluasi, Edge AI. "
           "Hasil berupa prototipe indikatif, bukan sertifikasi alat.")

ss = st.session_state
for key, val in [("ds", None), ("run", None), ("history", []), ("rob", None), ("cmp_m", None),
                 ("cmp_p", None), ("rej", None), ("pool", []), ("pool_key", 0)]:
    ss.setdefault(key, val)


def reset_results():
    ss["run"] = ss["rob"] = ss["cmp_m"] = ss["cmp_p"] = ss["rej"] = None


with st.sidebar:
    st.header("Pengaturan model")
    method = st.selectbox("Metode peringkat fitur", METHODS)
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
    st.subheader(f"Deteksi '{UNKNOWN_LABEL}'")
    conf_thr = st.slider("Ambang keyakinan minimum", 0.0, 0.95, 0.40, 0.05,
                         help="Prediksi dengan keyakinan di bawah ambang ini dilabeli tidak terdeteksi.")
    dist_factor = st.slider("Kelonggaran jarak ke pusat kelas (x)", 1.0, 3.0, 1.5, 0.1,
                            help="Makin kecil, makin ketat: audio yang pola suaranya jauh dari kelas "
                                 "tebakan lebih mudah ditolak.")

cfg = {"method": method, "redund": redund, "thr": thr, "kernel": kernel, "C": C, "gamma": gamma,
       "tol": tol, "k_manual": int(k_manual), "seed": int(seed)}

# Muat sampel bawaan otomatis (agar pengunjung langsung melihat hasil dengan data asli)
if ss["ds"] is None and not ss.get("auto_tried"):
    ss["auto_tried"] = True
    sroot = sample_root()
    if sroot:
        sc = list_classes(sroot)
        if len(sc) >= 2:
            with st.spinner("Memuat sampel Speech Commands bawaan..."):
                try:
                    ss["ds"] = build_from_folder(sroot, tuple(sc), 150, 40, int(seed))
                except Exception as e:
                    ss["startup_note"] = f"Dataset bawaan tidak dapat dimuat: {e}"
    if ss["ds"] is None:
        # Fallback agar tab fitur/model tidak kosong pada instalasi tanpa dataset.
        ss["ds"] = build_synthetic(80, int(seed))
        ss["startup_demo"] = True

tabs = st.tabs(["Panduan", "1. Data", "2. Sampling & ADC", "3. Fitur & model", "4. Eksperimen",
                "5. Analisis & prediksi", "6. Laporan"])
t_guide, t_data, t_adc, t_model, t_exp, t_pred, t_rep = tabs

# ---------------------------- PANDUAN ----------------------------------------
with t_guide:
    st.subheader("Alur kerja")
    st.markdown(
        "Pilih/unggah audio WAV -> validasi format & sampling -> preprocessing/segmentasi -> ekstraksi fitur "
        "-> seleksi fitur -> latih/uji SVM -> prediksi (atau 'Tidak terdeteksi') -> visualisasi & ekspor laporan.")
    st.markdown("**Urutan demo yang disarankan:** tab 1 (data) -> tab 3 (latih) -> tab 4 (eksperimen) -> "
                "tab 5 (unggah/rekam WAV) -> tab 6 (unduh laporan).")
    st.subheader("Letak tiap aspek penilaian")
    st.dataframe(pd.DataFrame([
        ("Relevansi elektronika (15%)", "Tab 2 (sampling, aliasing, kuantisasi, SNR), tab 3 (estimasi memori/komputasi Edge AI), tab 4 (ketahanan terhadap bit ADC dan noise)"),
        ("Ketepatan matematika & metode (25%)", "Implementasi manual FFT/mel/DCT/DWT, seleksi fitur eta^2, SVM"),
        ("Data, validasi & eksperimen (20%)", "Tab 1 (Speech Commands, split resmi, unggah WAV, rekaman sendiri), tab 3 (validasi silang, perbandingan metode & parameter, uji deteksi tidak terdeteksi), tab 4"),
        ("Dashboard & fungsionalitas (20%)", "Unggah/rekam WAV, validasi, grafik, prediksi atau 'Tidak terdeteksi', confusion matrix, histori, unduh laporan"),
        ("Interpretasi & dokumentasi (15%)", "Tab 6 (laporan dengan interpretasi otomatis)"),
        ("Demo/presentasi (5%)", "Ikuti urutan demo di atas"),
    ], columns=["Aspek", "Di mana"]), hide_index=True)
    st.subheader("Catatan metodologis")
    st.markdown(
        "- Masukan utama hanya suara; label dipakai untuk evaluasi.\n"
        f"- Audio yang bukan salah satu kelas latih (mis. kata lain, noise, musik, senyap) akan diberi keterangan "
        f"**{UNKNOWN_LABEL}**. Ambangnya bisa diatur di sidebar.\n"
        "- Pastikan kelas yang dipakai tersedia di dataset; tambah rekaman sendiri bila perlu.\n"
        "- Hasil adalah prototipe indikatif, bukan sertifikasi alat.\n"
        "- Dataset: Speech Commands (Warden, 2018, arXiv:1804.03209). Cek lisensi dan split train/test di "
        "[halaman dataset](https://www.tensorflow.org/datasets/catalog/speech_commands).")

# ---------------------------- 1. DATA ----------------------------------------
with t_data:
    st.subheader("Sumber data")
    if ss.get("startup_demo"):
        st.warning("Dataset demo sintetis dimuat otomatis agar aplikasi langsung bisa dicoba. Ini bukan rekaman suara manusia dan tidak boleh dipakai sebagai hasil evaluasi akhir. Muat dataset Speech Commands atau WAV nyata untuk pengujian proyek.")
    if ss.get("startup_note"):
        st.error(ss["startup_note"])
    sroot = sample_root()
    options = (["Sampel bawaan (data_sampel)"] if sroot else []) + [
        "Folder lokal Speech Commands", "Unggah file WAV", "Demo sintetis (tanpa dataset)"]
    src = st.radio("Sumber", options, horizontal=True)
    c1, c2 = st.columns(2)
    n_train = c1.number_input("Maks. data latih per kelas", 20, 3000, 150, 10)
    n_test = c2.number_input("Maks. data uji per kelas", 5, 1000, 40, 5)

    root = None
    if src.startswith("Sampel"):
        root = sroot
    elif src.startswith("Folder"):
        root = st.text_input("Path folder (berisi subfolder per kelas)", "")

    if src.startswith("Unggah"):
        st.markdown(f"Unggah file WAV langsung (tanpa ZIP). Beri label per kelas lalu tambahkan ke daftar. "
                    f"Butuh minimal 2 kelas dan {MIN_PER_CLASS} file per kelas.")
        mode = st.radio("Cara memberi label",
                        ["Satu label untuk semua file yang diunggah",
                         "Dari awalan nama file (mis. yes_01.wav -> yes)"])
        by_one = mode.startswith("Satu")
        manual_lab = st.text_input("Label kelas", key="pool_label") if by_one else ""
        files = st.file_uploader("File WAV", type="wav", accept_multiple_files=True,
                                 key=f"pool_up_{ss['pool_key']}")
        can_add = bool(files) and (not by_one or bool(manual_lab.strip()))
        if st.button("Tambahkan ke daftar", disabled=not can_add):
            for f in files:
                lab = manual_lab.strip() if by_one else label_from_filename(f.name)
                ss["pool"].append((lab, f.getvalue(), f.name))
            ss["pool_key"] += 1
            st.rerun()
        if ss["pool"]:
            cnt = pd.Series([p[0] for p in ss["pool"]]).value_counts().sort_index()
            st.dataframe(cnt.rename("jumlah file").to_frame())
            few = [c for c, n in cnt.items() if n < MIN_PER_CLASS]
            if few:
                st.warning(f"Kelas dengan file kurang dari {MIN_PER_CLASS}: {', '.join(few)}.")
            b1, b2 = st.columns(2)
            if b1.button("Bangun dataset dari WAV", type="primary", disabled=len(cnt) < 2 or bool(few)):
                with st.spinner("Membaca audio dan mengekstraksi fitur..."):
                    try:
                        ds_new, bad = build_from_blobs([(l, b) for l, b, _ in ss["pool"]], int(seed))
                        if len(ds_new["X"]) == 0:
                            raise ValueError("Tidak ada file WAV valid yang berhasil diproses.")
                        ss["ds"] = ds_new
                        reset_results()
                        ss["startup_demo"] = False
                        if bad:
                            st.warning(f"{bad} file gagal dibaca dan dilewati.")
                    except Exception as e:
                        st.error(f"Dataset unggahan gagal dibuat: {e}")
            if b2.button("Kosongkan daftar"):
                ss["pool"] = []
                st.rerun()

    if root and os.path.isdir(root):
        avail = list_classes(root)
        chosen = st.multiselect("Kelas yang dipakai", avail, default=[c for c in DEFAULT_CLASSES if c in avail])
        missing = [c for c in DEFAULT_CLASSES if c not in avail]
        if missing:
            st.info(f"Kelas berikut tidak ada di sumber ini: {', '.join(missing)}. "
                    "Bila dibutuhkan, tambahkan rekaman sendiri (di bawah).")
        if st.button("Muat & ekstraksi fitur", type="primary", disabled=len(chosen) < 2):
            with st.spinner("Membaca audio dan mengekstraksi fitur..."):
                try:
                    ss["ds"] = build_from_folder(root, tuple(chosen), int(n_train), int(n_test), int(seed))
                    reset_results()
                    ss["startup_demo"] = False
                except Exception as e:
                    st.error(f"Dataset gagal dimuat: {e}")
    elif src.startswith("Demo"):
        if st.button("Bangkitkan data demo", type="primary"):
            with st.spinner("Membangkitkan sinyal..."):
                ss["ds"] = build_synthetic(80, int(seed))
                ss["startup_demo"] = True
                reset_results()
    elif root:
        st.error("Path folder tidak ditemukan.")

    ds = ss["ds"]
    if ds is not None:
        st.success(f"Dataset siap: {ds['sumber']}")
        df = pd.DataFrame({"kelas": ds["y"], "split": ds["split"]})
        st.dataframe(pd.crosstab(df["kelas"], df["split"]))
        if not ds.get("official_split"):
            st.caption("Split memakai pembagian acak 80/20 per kelas (testing_list.txt resmi tidak ditemukan).")
        else:
            st.caption("Split memakai daftar uji resmi Speech Commands (testing_list.txt).")

        st.subheader("Tambah rekaman sendiri (opsional)")
        lab = st.text_input("Label kelas rekaman")
        ups = st.file_uploader("WAV rekaman", type="wav", accept_multiple_files=True, key="extra")
        mic_add = st.audio_input("Atau rekam langsung (1 detik)", key="mic_add") if hasattr(st, "audio_input") else None
        if st.button("Tambahkan ke dataset", disabled=not (lab and (ups or mic_add))):
            blobs = [u.getvalue() for u in ups] + ([mic_add.getvalue()] if mic_add else [])
            ds, ok, bad = add_recordings(ds, lab.strip(), blobs, int(seed))
            ss["ds"] = ds
            reset_results()
            st.success(f"{ok} rekaman ditambahkan" + (f", {bad} gagal dibaca" if bad else ""))
            st.rerun()

# ---------------------------- 2. SAMPLING & ADC ------------------------------
with t_adc:
    st.subheader("Sampling, aliasing, dan kuantisasi ADC")
    st.markdown("Sinyal analog diambil contohnya secara berkala sesuai frekuensi sampling, lalu amplitudonya "
                "dibulatkan ke sejumlah tingkat sesuai resolusi ADC. Geser parameter di bawah untuk melihat akibatnya.")
    a1, a2, a3 = st.columns(3)
    f0 = a1.slider("Frekuensi sinyal f0 (Hz)", 100, 8000, 1000, 50)
    fs = a2.slider("Frekuensi sampling fs (Hz)", 1000, 16000, 8000, 500)
    nb = a3.slider("Resolusi ADC N (bit)", 2, 16, 8)

    FINE = 192000
    t = np.arange(int(FINE * 0.004)) / FINE
    n = np.arange(int(fs * 0.004)) / fs
    xs = np.sin(2 * np.pi * f0 * n)
    xq = quantize(xs, nb)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(t * 1000, np.sin(2 * np.pi * f0 * t), color="gray", lw=1, label="Sinyal analog")
    ax.stem(n * 1000, xs, linefmt="C0-", markerfmt="C0o", basefmt=" ", label="Sampel")
    ax.step(n * 1000, xq, where="post", color="C3", lw=1.2, label=f"Terkuantisasi {nb} bit")
    ax.set(xlabel="Waktu (ms)", ylabel="Amplitudo", title="4 ms pertama")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    show(fig)

    nn = np.arange(fs) / fs
    sig = np.sin(2 * np.pi * f0 * nn)
    q = quantize(sig, nb)
    snr_meas = 10 * np.log10(np.mean(sig ** 2) / (np.mean((q - sig) ** 2) + 1e-18))
    f_alias = abs(f0 - fs * round(f0 / fs))
    f_meas = np.fft.rfftfreq(len(sig), 1 / fs)[int(np.argmax(np.abs(np.fft.rfft(sig))))]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Batas Nyquist (fs/2)", f"{fs / 2:.0f} Hz")
    m2.metric("Frekuensi terukur", f"{f_meas:.0f} Hz")
    m3.metric("SNR kuantisasi terukur", f"{snr_meas:.1f} dB")
    m4.metric("SNR kuantisasi teoretis", f"{6.02 * nb + 1.76:.1f} dB")
    if f0 > fs / 2:
        st.error(f"Aliasing: f0 = {f0} Hz melebihi fs/2 = {fs / 2:.0f} Hz, sehingga terbaca sebagai "
                 f"{f_alias:.0f} Hz. Untuk suara ucapan (energi sampai sekitar 8 kHz) dipakai fs = 16 kHz "
                 "dan di perangkat nyata perlu filter anti-aliasing sebelum ADC.")
    else:
        st.success("Syarat Nyquist terpenuhi (f0 < fs/2): frekuensi sinyal terbaca benar.")
    st.caption("Setiap tambahan 1 bit ADC menaikkan SNR kuantisasi sekitar 6 dB. Efek jumlah bit dan noise pada "
               "akurasi klasifikasi diuji di tab 4.")

# ---------------------------- 3. FITUR & MODEL -------------------------------
with t_model:
    ds = ss["ds"]
    if ds is None:
        st.info("Muat dataset di tab 1 terlebih dahulu.")
    elif (ds["split"] == "test").sum() == 0:
        st.error("Data uji kosong. Perbesar jumlah data atau cek split.")
    else:
        if st.button("Latih & evaluasi", type="primary"):
            with st.spinner("Menghitung peringkat fitur, sweep jumlah fitur, melatih SVM..."):
                try:
                    ss["run"] = run_training(ds, dict(cfg))
                    ss["rob"] = ss["cmp_m"] = ss["cmp_p"] = ss["rej"] = None
                except Exception as e:
                    ss["run"] = None
                    st.error(f"Pelatihan belum dapat dijalankan: {e}")
        r = ss["run"]
        if r is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Akurasi uji", f"{r['acc'] * 100:.1f}%")
            m2.metric("Fitur dipakai (k)", f"{r['k_final']} dari {len(FEAT_NAMES)}")
            m3.metric("Fitur minimum (toleransi)", r["k_min"])
            m4.metric("Waktu inferensi (PC)", f"{r['ms']:.2f} ms")

            a, b = st.columns(2)
            with a:
                st.markdown("**Peringkat fitur** (" + r["cfg"]["method"] + ")")
                top = r["order"][:15]
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.barh([FEAT_NAMES[i] for i in top][::-1], r["scores"][top][::-1])
                ax.set(xlabel="Skor")
                fig.tight_layout()
                show(fig)
            with b:
                st.markdown("**Akurasi vs jumlah fitur**")
                sw = r["sweep"]
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.errorbar(sw["k"], sw["akurasi_cv"], yerr=sw["cv_std"], fmt="o-", capsize=3,
                            label="Validasi silang (latih)")
                ax.plot(sw["k"], sw["akurasi_uji"], "s--", label="Uji")
                ax.axvline(r["k_min"], color="gray", ls=":", label=f"k minimum = {r['k_min']}")
                ax.set(xlabel="Jumlah fitur (k)", ylabel="Akurasi")
                ax.legend()
                fig.tight_layout()
                show(fig)
            st.dataframe(sw.style.format({"akurasi_cv": "{:.3f}", "cv_std": "{:.3f}", "akurasi_uji": "{:.3f}"}))
            st.markdown("**Fitur terpilih:** " + ", ".join(FEAT_NAMES[i] for i in r["idx"]))

            c, d = st.columns(2)
            with c:
                show(fig_cm(r["cm"], r["classes"]))
            with d:
                st.markdown("**Laporan per kelas**")
                st.dataframe(r["report"].round(3))

            st.subheader(f"Uji deteksi '{UNKNOWN_LABEL}'")
            ss["rej"] = rejection_summary(ds, r, conf_thr, dist_factor, int(seed))
            rj = ss["rej"]
            e1, e2, e3 = st.columns(3)
            e1.metric("Data uji sah yang ikut ditolak", f"{rj['rate_test'] * 100:.1f}%")
            e2.metric("Akurasi pada data yang diterima",
                      "-" if np.isnan(rj["acc_diterima"]) else f"{rj['acc_diterima'] * 100:.1f}%")
            e3.metric(f"Sinyal asing terdeteksi '{UNKNOWN_LABEL}'", f"{rj['unk_rate'] * 100:.1f}%")
            st.caption(f"Sinyal asing = {rj['n_unk']} sinyal buatan (white noise, nada murni, dengung 50 Hz) yang bukan "
                       "ucapan. Atur ambang di sidebar: ambang lebih ketat menolak lebih banyak sinyal asing, "
                       "tetapi ucapan sah ikut lebih sering ditolak.")

            st.subheader("Estimasi kebutuhan di perangkat embedded")
            st.dataframe(edge_estimate(r), hide_index=True)
            st.caption("Angka adalah estimasi kasar dari ukuran model dan jumlah operasi, bukan pengukuran di "
                       "mikrokontroler. Waktu inferensi di atas diukur di PC.")

            st.subheader("Perbandingan metode seleksi fitur")
            if st.button("Bandingkan 3 metode seleksi"):
                with st.spinner("Membandingkan..."):
                    ss["cmp_m"] = compare_methods(ds, r["cfg"])
            if ss["cmp_m"] is not None:
                piv = ss["cmp_m"].pivot(index="metode", columns="k", values="akurasi_uji")
                st.markdown("Akurasi uji menurut metode (baris) dan jumlah fitur k (kolom):")
                st.dataframe(piv.style.format("{:.3f}"))

            st.subheader("Perbandingan parameter SVM")
            if st.button("Jalankan perbandingan (kernel x C)"):
                with st.spinner("Membandingkan..."):
                    ss["cmp_p"] = compare_params(ds, r)
            if ss["cmp_p"] is not None:
                st.dataframe(ss["cmp_p"].style.format({"akurasi_cv": "{:.3f}", "akurasi_uji": "{:.3f}"}))

# ---------------------------- 4. EKSPERIMEN ----------------------------------
with t_exp:
    ds, r = ss["ds"], ss["run"]
    if ds is None or r is None:
        st.info("Latih model di tab 3 terlebih dahulu.")
    elif ds.get("raw_test") is None or len(ds["raw_test"]) == 0:
        st.warning("Sinyal mentah data uji tidak tersedia.")
    else:
        st.subheader("Ketahanan model terhadap resolusi ADC dan noise")
        st.markdown("Sinyal uji dimodifikasi (kuantisasi N bit atau penambahan white noise pada SNR tertentu), "
                    "lalu diprediksi dengan model yang sama. Ini menjawab: berapa bit ADC dan seberapa bersih "
                    "sinyal yang dibutuhkan agar perintah tetap terbaca?")
        if st.button("Jalankan eksperimen", type="primary"):
            with st.spinner("Mengekstraksi ulang fitur dari sinyal uji yang dimodifikasi..."):
                ss["rob"] = run_robustness(ds, r, int(seed))
        rob = ss["rob"]
        if rob:
            st.metric("Akurasi tanpa gangguan", f"{rob['clean'] * 100:.1f}%")
            a, b = st.columns(2)
            with a:
                fig, ax = plt.subplots(figsize=(5, 3.2))
                ax.plot(rob["bits"]["bit_ADC"], rob["bits"]["akurasi"], "o-")
                ax.axhline(rob["clean"], color="gray", ls=":")
                ax.invert_xaxis()
                ax.set(xlabel="Resolusi ADC (bit)", ylabel="Akurasi", title="Akurasi vs bit ADC")
                fig.tight_layout()
                show(fig)
            with b:
                fig, ax = plt.subplots(figsize=(5, 3.2))
                ax.plot(rob["snr"]["SNR_dB"], rob["snr"]["akurasi"], "o-")
                ax.axhline(rob["clean"], color="gray", ls=":")
                ax.set(xlabel="SNR (dB)", ylabel="Akurasi", title="Akurasi vs noise")
                fig.tight_layout()
                show(fig)
            st.dataframe(rob["bits"].style.format({"akurasi": "{:.3f}"}))
            st.dataframe(rob["snr"].style.format({"akurasi": "{:.3f}"}))

# ---------------------------- 5. ANALISIS & PREDIKSI -------------------------
with t_pred:
    up = st.file_uploader("Unggah audio WAV", type="wav")
    mic = st.audio_input("Atau rekam langsung") if hasattr(st, "audio_input") else None
    blob = up.getvalue() if up is not None else (mic.getvalue() if mic is not None else None)
    fname = up.name if up is not None else "rekaman_mikrofon.wav"
    if blob is not None:
        try:
            x_raw, sr0, info = read_wav(io.BytesIO(blob))
        except Exception as e:
            st.error(f"File WAV tidak valid: {e}")
            blob = None
    if blob is not None:
        st.audio(blob, format="audio/wav")
        st.markdown("**Validasi format & sampling**")
        for lvl, msg in validate(info):
            getattr(st, lvl)(msg)
        x = preprocess(x_raw, sr0)

        s1, s2 = st.columns(2)
        bits_sim = s1.selectbox("Simulasi ADC (bit)", ["Tanpa", 16, 12, 10, 8, 6, 4], index=0)
        snr_sim = s2.selectbox("Simulasi noise (SNR dB)", ["Tanpa", 30, 20, 10, 0], index=0)
        xs_ = x
        if bits_sim != "Tanpa":
            xs_ = quantize(xs_, int(bits_sim))
        if snr_sim != "Tanpa":
            xs_ = add_noise(xs_, float(snr_sim), np.random.default_rng(0))
        vec, aux = analyze(xs_)

        a, b = st.columns(2)
        with a:
            show(fig_waveform(xs_))
            show(fig_image(10 * np.log10(aux["spec"].T + 1e-10), "Spektrogram (dB)", "Frekuensi (Hz)",
                           [0, 1, 0, SR / 2]))
            show(fig_dwt(aux["dwt"]))
        with b:
            show(fig_spectrum(xs_))
            show(fig_image(aux["mfcc"].T, "MFCC", "Koefisien", [0, 1, 1, N_MFCC]))

        with st.expander("Nilai fitur"):
            st.dataframe(pd.DataFrame({"fitur": FEAT_NAMES, "nilai": vec, "arti": [arti_fitur(n) for n in FEAT_NAMES]}))

        r = ss["run"]
        if r is None:
            st.info("Latih model di tab 3 untuk mendapatkan prediksi.")
        else:
            t0 = time.perf_counter()
            label, pred, proba, classes, dist, lim, reasons = decide(
                r, vec, conf_thr, dist_factor, info["puncak"])
            ms = (time.perf_counter() - t0) * 1000
            if label == UNKNOWN_LABEL:
                st.warning(f"**{UNKNOWN_LABEL}**: audio ini tidak dikenali sebagai salah satu perintah "
                           f"({', '.join(classes)}).")
                st.caption("Alasan: " + "; ".join(reasons) +
                           f". Tebakan terdekat: {pred} ({proba.max() * 100:.1f}%).")
            else:
                st.success(f"Prediksi: **{label}** (keyakinan {proba.max() * 100:.1f}%)")
            fig, ax = plt.subplots(figsize=(6, 2.6))
            ax.bar(classes, proba)
            ax.axhline(conf_thr, color="gray", ls=":", label="ambang keyakinan")
            ax.legend(fontsize=8)
            ax.set(ylabel="Probabilitas", title="Probabilitas per kelas")
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
            fig.tight_layout()
            show(fig)
            if st.button("Simpan ke histori"):
                ss["history"].append({
                    "waktu": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "file": fname,
                    "sr_asli": info["sr_asli"], "durasi_s": round(info["durasi_s"], 2),
                    "sim_bit": bits_sim, "sim_snr_db": snr_sim,
                    "prediksi": label, "tebakan_terdekat": pred,
                    "keyakinan": round(float(proba.max()), 3),
                    "k_fitur": r["k_final"], "inferensi_ms": round(ms, 2)})
                st.toast("Tersimpan")

# ---------------------------- 6. LAPORAN -------------------------------------
with t_rep:
    st.subheader("Histori pengujian")
    if ss["history"]:
        h = pd.DataFrame(ss["history"])
        st.dataframe(h)
        st.download_button("Unduh histori (CSV)", h.to_csv(index=False), "histori.csv", "text/csv")
    else:
        st.caption("Belum ada histori. Simpan hasil prediksi dari tab 5.")

    ds, r = ss["ds"], ss["run"]
    if r is not None:
        st.subheader("Interpretasi hasil")
        st.markdown(interpretasi(ds, r, ss["rob"]))
        md = build_report(ds, r, ss["rob"], ss["cmp_m"], ss["cmp_p"], ss["rej"])
        st.download_button("Unduh laporan (Markdown)", md, "laporan_proyek23.md", "text/markdown")
        with st.expander("Pratinjau laporan"):
            st.markdown(md)
        st.caption("Tip: jalankan tab 4 dan perbandingan di tab 3 lebih dulu agar laporan memuat semua eksperimen.")
    else:
        st.caption("Latih model untuk membuat laporan.")
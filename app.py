import os
import io
import csv
import time
import hashlib
import tarfile
import tempfile
import warnings
import urllib.request
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import librosa
import matplotlib.pyplot as plt
from scipy.io import wavfile

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")

# ==========================================
# KONFIGURASI UTAMA
# ==========================================

st.set_page_config(
    page_title="Audio Command Detection - NRP 23",
    page_icon="🎙️",
    layout="wide",
)

SAMPLE_RATE = 16000
DURATION = 1.0
N_MFCC = 20
TARGET_LENGTH = int(SAMPLE_RATE * DURATION)
CLASSES = ["NO", "NON_COMMAND", "YES"]
NEGATIVE_DIR = os.path.join("data", "negative")
CUSTOM_DIR = os.path.join("data", "custom")

SPEECH_COMMANDS_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/data/"
    "speech_commands_test_set_v0.02.tar.gz"
)
ESC50_META_URL = (
    "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv"
)
ESC50_AUDIO_BASE = (
    "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/"
)


def build_feature_names(n_mfcc=N_MFCC):
    names = []
    for stat in ["MFCC_mean", "MFCC_std", "Delta_mean", "Delta_std"]:
        for i in range(1, n_mfcc + 1):
            names.append(f"{stat}_{i}")
    return names


FEATURE_NAMES = build_feature_names(N_MFCC)

# ==========================================
# HEADER SESUAI EXCEL NRP 23
# ==========================================

st.title("🎙️ Seleksi Fitur Audio untuk Klasifikasi Perintah Embedded")
st.caption(
    "Proyek Matematika 3 | NRP 23 (SOAL 32 / RPL 26.20) | D4 Teknik Elektronika | "
    "Dataset: Speech Commands | Metode: MFCC + Korelasi/Importance + SVM"
)

st.info(
    "Prototipe indikatif untuk klasifikasi perintah suara **EMBEDDED (`YES` / `NO`)** "
    "vs **NON-EMBEDDED (`NON_COMMAND`, batuk, tepuk tangan, dan suara non-perintah lainnya)**. "
    "Hasil sistem merupakan prototipe indikatif, bukan sertifikasi alat."
)

# ==========================================
# PEMBACAAN & PREPROCESSING AUDIO
# ==========================================


def load_audio_bytes(audio_bytes):
    """Membaca file WAV dari bytes secara andal (PCM int16/int32/uint8/float32)."""
    try:
        sr, audio = wavfile.read(io.BytesIO(audio_bytes))
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        elif audio.dtype == np.int32:
            audio = audio.astype(np.float32) / 2147483648.0
        elif audio.dtype == np.uint8:
            audio = (audio.astype(np.float32) - 128.0) / 128.0
        else:
            audio = audio.astype(np.float32)

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        orig_sr = int(sr)
        if orig_sr != SAMPLE_RATE:
            audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=SAMPLE_RATE)
        return audio, orig_sr
    except Exception:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        try:
            audio, sr = librosa.load(tmp_path, sr=SAMPLE_RATE, mono=True)
            return audio.astype(np.float32), int(sr)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


def preprocess_audio(audio, sr=SAMPLE_RATE):
    """
    Validasi sinyal, konversi mono/resampling, hapus DC offset,
    trim keheningan, pilih jendela aktif 1 detik, dan normalisasi amplitudo.
    """
    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)

    if len(audio) == 0:
        raise ValueError("Audio kosong.")

    audio = audio - float(np.mean(audio))
    if np.max(np.abs(audio)) < 0.002:
        raise ValueError("Audio terlalu hening atau kosong.")

    trimmed, _ = librosa.effects.trim(audio, top_db=25)
    if len(trimmed) < 800:
        trimmed = audio

    if len(trimmed) < TARGET_LENGTH:
        segment = np.pad(trimmed, (0, TARGET_LENGTH - len(trimmed)))
    elif len(trimmed) > TARGET_LENGTH:
        hop = int(0.1 * SAMPLE_RATE)
        best_start = 0
        best_energy = -1.0
        for start in range(0, len(trimmed) - TARGET_LENGTH + 1, hop):
            window = trimmed[start : start + TARGET_LENGTH]
            energy = float(np.sum(window ** 2))
            if energy > best_energy:
                best_energy = energy
                best_start = start
        segment = trimmed[best_start : best_start + TARGET_LENGTH]
    else:
        segment = trimmed

    segment = segment - float(np.mean(segment))
    if np.max(np.abs(segment)) < 0.002:
        raise ValueError("Segmen aktif audio terlalu hening.")

    segment = segment / (np.max(np.abs(segment)) + 1e-8)
    return segment


def extract_features_from_segment(segment):
    """
    Ekstraksi 80 fitur MFCC (c1..c20, tanpa c0 energi mentah) + Delta MFCC
    yang dirata-rata khusus pada frame aktif agar tahan terhadap durasi & mic berbeda.
    """
    clean = segment - float(np.mean(segment))
    clean = np.append(clean[0], clean[1:] - 0.97 * clean[:-1]).astype(np.float32)

    mfcc_full = librosa.feature.mfcc(
        y=clean,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC + 1,
        n_fft=512,
        hop_length=160,
    )
    mfcc = mfcc_full[1:, :]
    delta = librosa.feature.delta(mfcc)

    frame_rms = librosa.feature.rms(y=segment, frame_length=512, hop_length=160)[0]
    active_mask = frame_rms >= (0.15 * (float(np.max(frame_rms)) + 1e-8))

    min_len = min(len(active_mask), mfcc.shape[1])
    active_mask = active_mask[:min_len]
    mfcc = mfcc[:, :min_len]
    delta = delta[:, :min_len]

    if int(np.sum(active_mask)) < 5:
        active_mask = np.ones(min_len, dtype=bool)

    mfcc_act = mfcc[:, active_mask]
    delta_act = delta[:, active_mask]

    features = np.concatenate(
        [
            np.mean(mfcc_act, axis=1),
            np.std(mfcc_act, axis=1),
            np.mean(delta_act, axis=1),
            np.std(delta_act, axis=1),
        ]
    )
    return features.astype(np.float32), mfcc


def extract_features(audio, sr=SAMPLE_RATE):
    segment = preprocess_audio(audio, sr)
    features, _ = extract_features_from_segment(segment)
    return features


def analyze_acoustic_gate(segment):
    """
    Menganalisis karakteristik akustik pada bagian aktif sinyal untuk mendeteksi
    suara impulsif singkat (tepuk tangan) dan letupan non-ucapan (batuk/noise).
    """
    active_samples = segment[np.abs(segment) >= 0.03]
    if len(active_samples) < 400:
        active_samples = segment

    rms_active = float(np.sqrt(np.mean(active_samples ** 2)) + 1e-8)
    crest_factor = float(np.max(np.abs(segment)) / rms_active)

    frame_rms = librosa.feature.rms(y=segment, frame_length=400, hop_length=160)[0]
    max_frame_rms = float(np.max(frame_rms) + 1e-8)
    active_mask = frame_rms >= (0.20 * max_frame_rms)
    active_ratio = float(np.mean(active_mask))

    flatness = librosa.feature.spectral_flatness(
        y=segment, n_fft=512, hop_length=160
    )[0]
    if np.any(active_mask):
        mean_flatness = float(np.mean(flatness[active_mask]))
    else:
        mean_flatness = float(np.mean(flatness))

    top_indices = np.argsort(frame_rms)[-15:]
    lag_min = int(SAMPLE_RATE / 350)
    lag_max = int(SAMPLE_RATE / 80)
    frame_corrs = []

    for idx in top_indices:
        start = idx * 160
        end = start + 400
        if end > len(segment):
            continue
        frame = segment[start:end] - np.mean(segment[start:end])
        denom = float(np.sum(frame ** 2))
        if denom < 1e-6:
            continue
        ac = np.correlate(frame, frame, mode="full")[len(frame) - 1 :]
        ac_norm = ac / (denom + 1e-8)
        if len(ac_norm) > lag_max:
            frame_corrs.append(float(np.max(ac_norm[lag_min:lag_max])))

    voiced_score = float(np.percentile(frame_corrs, 75)) if frame_corrs else 0.0

    is_impulse = active_ratio < 0.08 and crest_factor > 6.5
    is_non_speech = voiced_score < 0.30 and mean_flatness > 0.04

    reason = "Pola ucapan terdeteksi"
    if is_impulse:
        reason = (
            "Terdeteksi suara impulsif sangat singkat (ciri tepuk tangan / ketukan)"
        )
    elif is_non_speech:
        reason = (
            "Terdeteksi letupan aperiodik / non-vokal (ciri batuk, tepuk tangan, atau noise)"
        )

    return {
        "is_speech_like": not (is_impulse or is_non_speech),
        "reason": reason,
        "crest_factor": crest_factor,
        "active_ratio": active_ratio,
        "voiced_score": voiced_score,
        "mean_flatness": mean_flatness,
    }


# ==========================================
# MEMUAT DATASET SPEECH COMMANDS, ESC-50 & CUSTOM
# ==========================================


@st.cache_data(show_spinner=False)
def load_speech_commands(limit=350):
    samples = {"yes": [], "no": [], "negative": []}
    counts = {"yes": 0, "no": 0, "negative": 0}
    neg_per_word = {}

    req = urllib.request.Request(
        SPEECH_COMMANDS_URL,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        with tarfile.open(fileobj=resp, mode="r|gz") as tf:
            for member in tf:
                if not member.isfile() or not member.name.lower().endswith(".wav"):
                    continue

                parts = [
                    p
                    for p in member.name.replace("\\", "/").split("/")
                    if p and p != "."
                ]
                if len(parts) < 2:
                    continue

                label_name = parts[-2].lower()

                if label_name == "yes":
                    target = "yes"
                elif label_name == "no":
                    target = "no"
                else:
                    target = "negative"
                    if neg_per_word.get(label_name, 0) >= 40:
                        continue

                if counts[target] >= limit:
                    if all(v >= limit for v in counts.values()):
                        break
                    continue

                extracted = tf.extractfile(member)
                if extracted is None:
                    continue

                try:
                    wav_bytes = extracted.read()
                    audio, sr = load_audio_bytes(wav_bytes)
                    features = extract_features(audio, sr)
                    samples[target].append(features)
                    counts[target] += 1
                    if target == "negative":
                        neg_per_word[label_name] = (
                            neg_per_word.get(label_name, 0) + 1
                        )
                except Exception:
                    continue

                if all(v >= limit for v in counts.values()):
                    break

    return samples


@st.cache_data(show_spinner=False)
def load_esc50_non_speech(max_per_cat=15):
    """
    Memuat sampel nyata batuk (coughing) dan tepuk tangan (clapping) dari fold 2-5 ESC-50
    sebagai penguat kelas NON_COMMAND (fold 1 tetap bersih untuk pengujian).
    """
    features_list = []
    counts = {"coughing": 0, "clapping": 0}

    try:
        req = urllib.request.Request(
            ESC50_META_URL, headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            csv_text = resp.read().decode("utf-8")

        reader = csv.DictReader(io.StringIO(csv_text))
        for row in reader:
            cat = row.get("category", "").strip()
            fold = str(row.get("fold", "")).strip()
            if cat not in counts or fold == "1":
                continue
            if counts[cat] >= max_per_cat:
                if all(v >= max_per_cat for v in counts.values()):
                    break
                continue

            fn = row.get("filename", "").strip()
            if not fn:
                continue

            try:
                wav_req = urllib.request.Request(
                    ESC50_AUDIO_BASE + fn, headers={"User-Agent": "Mozilla/5.0"}
                )
                with urllib.request.urlopen(wav_req, timeout=20) as wresp:
                    audio, sr = load_audio_bytes(wresp.read())
                features = extract_features(audio, sr)
                features_list.append(features)
                counts[cat] += 1
            except Exception:
                continue
    except Exception:
        pass

    return features_list


def load_wav_folder(folder):
    samples = []
    if not os.path.exists(folder):
        return samples

    for root, _, files in os.walk(folder):
        for file in files:
            if not file.lower().endswith(".wav"):
                continue
            path = os.path.join(root, file)
            try:
                with open(path, "rb") as f:
                    audio, sr = load_audio_bytes(f.read())
                features = extract_features(audio, sr)
                samples.append(features)
            except Exception:
                continue

    return samples


def count_custom_files():
    total = 0
    for d in [NEGATIVE_DIR, CUSTOM_DIR]:
        if os.path.exists(d):
            total += sum(
                1
                for _, _, fs in os.walk(d)
                for f in fs
                if f.lower().endswith(".wav")
            )
    return total


# ==========================================
# SELEKSI FITUR & EKSPERIMEN FITUR MINIMUM
# ==========================================


def compute_feature_rankings(X_train, y_train):
    correlations = np.zeros(X_train.shape[1], dtype=np.float64)

    for cls in CLASSES:
        binary_target = (y_train == cls).astype(float)
        if np.std(binary_target) == 0:
            continue
        for i in range(X_train.shape[1]):
            if np.std(X_train[:, i]) == 0:
                continue
            corr = np.corrcoef(X_train[:, i], binary_target)[0, 1]
            if np.isfinite(corr):
                correlations[i] = max(correlations[i], abs(float(corr)))

    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
    )
    rf.fit(X_train, y_train)
    importance = rf.feature_importances_

    norm_corr = correlations / (np.max(correlations) + 1e-8)
    norm_imp = importance / (np.max(importance) + 1e-8)
    combined_score = 0.5 * norm_corr + 0.5 * norm_imp

    return correlations, importance, combined_score


def run_feature_sweep(
    X_train,
    X_test,
    y_train,
    y_test,
    correlations,
    importance,
    combined_score,
):
    scaler_all = StandardScaler()
    X_tr_all = scaler_all.fit_transform(X_train)
    X_te_all = scaler_all.transform(X_test)

    n_total = X_train.shape[1]
    k_candidates = [
        k for k in [3, 5, 8, 10, 13, 16, 20, 25, 30, 40, 60, 80] if k <= n_total
    ]
    if n_total not in k_candidates:
        k_candidates.append(n_total)

    rankings = {
        "Korelasi": np.argsort(correlations),
        "RF Importance": np.argsort(importance),
        "Gabungan": np.argsort(combined_score),
    }

    sweep_rows = []
    for k in k_candidates:
        row = {
            "Jumlah Fitur": k,
            "Reduksi (%)": round((1 - k / n_total) * 100, 1),
        }
        for method_name, order in rankings.items():
            idx = order[-k:]
            svm_tmp = SVC(
                kernel="rbf",
                C=5,
                gamma="scale",
                class_weight="balanced",
                random_state=42,
            )
            svm_tmp.fit(X_tr_all[:, idx], y_train)
            t0 = time.perf_counter()
            preds = svm_tmp.predict(X_te_all[:, idx])
            infer_ms = ((time.perf_counter() - t0) / max(len(y_test), 1)) * 1000.0
            row[method_name] = round(accuracy_score(y_test, preds) * 100, 2)
            if method_name == "Gabungan":
                row["Inferensi (ms/sampel)"] = round(infer_ms, 4)
        sweep_rows.append(row)

    sweep_df = pd.DataFrame(sweep_rows)
    best_acc = sweep_df["Gabungan"].max()
    optimal_rows = sweep_df[sweep_df["Gabungan"] >= best_acc - 1.5]
    k_min_optimal = int(optimal_rows["Jumlah Fitur"].min())

    return sweep_df, k_min_optimal, rankings


# ==========================================
# TRAINING MODEL SVM
# ==========================================


@st.cache_resource(show_spinner="Memuat Speech Commands & melatih model SVM...")
def train_pipeline(limit_per_class=350, use_esc50_neg=True, custom_count_sig=0):
    data = load_speech_commands(limit=limit_per_class)

    X = []
    y = []

    for features in data["yes"]:
        X.append(features)
        y.append("YES")

    for features in data["no"]:
        X.append(features)
        y.append("NO")

    for features in data["negative"]:
        X.append(features)
        y.append("NON_COMMAND")

    esc50_count = 0
    if use_esc50_neg:
        esc50_feats = load_esc50_non_speech(max_per_cat=15)
        for features in esc50_feats:
            X.append(features)
            y.append("NON_COMMAND")
        esc50_count = len(esc50_feats)

    custom_counts = {"YES": 0, "NO": 0, "NON_COMMAND": 0}

    neg_legacy = load_wav_folder(NEGATIVE_DIR)
    for features in neg_legacy:
        X.append(features)
        y.append("NON_COMMAND")
    custom_counts["NON_COMMAND"] += len(neg_legacy)

    for cls in CLASSES:
        cls_samples = load_wav_folder(os.path.join(CUSTOM_DIR, cls))
        for features in cls_samples:
            X.append(features)
            y.append(cls)
        custom_counts[cls] += len(cls_samples)

    X = np.array(X)
    y = np.array(y)

    if len(X) == 0:
        raise ValueError("Dataset tidak ditemukan.")

    for cls in CLASSES:
        if np.sum(y == cls) < 2:
            raise ValueError(f"Data kelas {cls} tidak mencukupi.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    correlations, importance, combined_score = compute_feature_rankings(
        X_train, y_train
    )

    sweep_df, k_min_optimal, rankings = run_feature_sweep(
        X_train, X_test, y_train, y_test, correlations, importance, combined_score
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "correlations": correlations,
        "importance": importance,
        "combined_score": combined_score,
        "sweep_df": sweep_df,
        "k_min_optimal": k_min_optimal,
        "rankings": rankings,
        "dataset_counts": {
            "YES": len(data["yes"]) + custom_counts["YES"],
            "NO": len(data["no"]) + custom_counts["NO"],
            "NON_COMMAND": len(data["negative"]) + esc50_count + custom_counts["NON_COMMAND"],
            "ESC50_NEG": esc50_count,
            "CUSTOM_TOTAL": sum(custom_counts.values()),
        },
    }


def build_active_model(pipeline_data, method_choice, k_selected, svm_kernel):
    order = pipeline_data["rankings"][method_choice]
    selected = np.sort(order[-k_selected:])

    X_tr = pipeline_data["X_train"][:, selected]
    X_te = pipeline_data["X_test"][:, selected]
    y_tr = pipeline_data["y_train"]
    y_te = pipeline_data["y_test"]

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_te_scaled = scaler.transform(X_te)

    model = SVC(
        kernel=svm_kernel,
        C=5,
        gamma="scale",
        probability=True,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_tr_scaled, y_tr)
    preds = model.predict(X_te_scaled)

    scaler_full = StandardScaler()
    X_tr_full = scaler_full.fit_transform(pipeline_data["X_train"])
    X_te_full = scaler_full.transform(pipeline_data["X_test"])

    comp_rows = []
    for k_name, X_tr_c, X_te_c, n_feat in [
        ("Semua Fitur (80)", X_tr_full, X_te_full, pipeline_data["X_train"].shape[1]),
        (f"Fitur Terpilih ({len(selected)})", X_tr_scaled, X_te_scaled, len(selected)),
    ]:
        for krn in ["rbf", "linear"]:
            clf = SVC(
                kernel=krn,
                C=5,
                gamma="scale",
                class_weight="balanced",
                random_state=42,
            )
            clf.fit(X_tr_c, y_tr)
            t0 = time.perf_counter()
            p = clf.predict(X_te_c)
            ms = ((time.perf_counter() - t0) / max(len(y_te), 1)) * 1000.0
            comp_rows.append(
                {
                    "Skenario Fitur": k_name,
                    "Kernel SVM": krn.upper(),
                    "Jumlah Fitur": n_feat,
                    "Akurasi (%)": round(accuracy_score(y_te, p) * 100, 2),
                    "Inferensi (ms/sampel)": round(ms, 4),
                }
            )

    return {
        "model": model,
        "scaler": scaler,
        "selected": selected,
        "accuracy": accuracy_score(y_te, preds),
        "confusion_matrix": confusion_matrix(y_te, preds, labels=CLASSES),
        "report": classification_report(
            y_te, preds, labels=CLASSES, zero_division=0, output_dict=True
        ),
        "comparison_df": pd.DataFrame(comp_rows),
    }


# ==========================================
# SIDEBAR PENGATURAN
# ==========================================

st.sidebar.header("⚙️ Pengaturan Eksperimen")

use_esc50_neg = st.sidebar.checkbox(
    "Latih NON_COMMAND dengan Batuk & Tepuk Tangan (ESC-50)",
    value=True,
    help="Menambahkan sampel batuk & tepuk tangan dari ESC-50 (fold 2–5) ke kelas NON_COMMAND agar model SVM langsung mengenalinya.",
)

custom_files_now = count_custom_files()

try:
    pipeline_data = train_pipeline(
        limit_per_class=350,
        use_esc50_neg=use_esc50_neg,
        custom_count_sig=custom_files_now,
    )
except Exception as e:
    st.error(f"Gagal memuat dataset atau melatih model: {e}")
    st.warning(
        "Pastikan akses internet server aktif untuk mengunduh dataset resmi "
        "Speech Commands v0.02 dan file requirements.txt sudah terpasang."
    )
    st.stop()

selection_method = st.sidebar.selectbox(
    "Metode Seleksi Fitur",
    ["Gabungan", "Korelasi", "RF Importance"],
    index=0,
)

use_auto_k = st.sidebar.checkbox(
    f"Gunakan Fitur Minimum Optimal Otomatis ({pipeline_data['k_min_optimal']} fitur)",
    value=True,
)

if use_auto_k:
    k_selected = pipeline_data["k_min_optimal"]
else:
    k_selected = st.sidebar.slider(
        "Jumlah Fitur Terpilih (k)",
        min_value=3,
        max_value=len(FEATURE_NAMES),
        value=pipeline_data["k_min_optimal"],
        step=1,
    )

svm_kernel = st.sidebar.selectbox("Kernel SVM Aktif", ["rbf", "linear"], index=0)

confidence_threshold = (
    st.sidebar.slider(
        "Ambang Keyakinan Perintah Embedded (%)",
        min_value=40,
        max_value=90,
        value=55,
        step=5,
    )
    / 100.0
)

use_speech_gate = st.sidebar.checkbox(
    "Aktifkan Filter Non-Ucapan (Impuls / Noise)",
    value=True,
    help="Mendeteksi suara impulsif singkat (tepuk tangan) dan noise aperiodik agar otomatis berstatus NON-EMBEDDED.",
)

active_model = build_active_model(
    pipeline_data, selection_method, k_selected, svm_kernel
)

# ==========================================
# RINGKASAN MODEL & FITUR MINIMUM
# ==========================================

st.subheader("📊 Ringkasan Model & Efisiensi Fitur Embedded")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Akurasi Uji", f"{active_model['accuracy'] * 100:.2f}%")
m2.metric(
    "Fitur Minimum Aktif",
    f"{len(active_model['selected'])} / {len(FEATURE_NAMES)}",
)
m3.metric(
    "Reduksi Dimensi",
    f"{(1 - len(active_model['selected']) / len(FEATURE_NAMES)) * 100:.1f}%",
)
m4.metric(
    "Data YES / NO",
    f"{pipeline_data['dataset_counts']['YES']} / {pipeline_data['dataset_counts']['NO']}",
)
m5.metric(
    "Data NON_COMMAND",
    f"{pipeline_data['dataset_counts']['NON_COMMAND']} (ESC50: {pipeline_data['dataset_counts']['ESC50_NEG']}, Custom: {pipeline_data['dataset_counts']['CUSTOM_TOTAL']})",
)

# ==========================================
# TAB UTAMA DASHBOARD
# ==========================================

tab_uji, tab_seleksi, tab_evaluasi, tab_riwayat = st.tabs(
    [
        "🎤 Uji Audio (Embedded vs Non-Embedded)",
        "🔬 Seleksi Fitur & Fitur Minimum",
        "📈 Confusion Matrix & Perbandingan SVM",
        "📋 Histori Pengujian & Ekspor Laporan",
    ]
)

# ------------------------------------------
# TAB 1: PENGUJIAN UPLOAD WAV / REKAM MIKROFON
# ------------------------------------------
with tab_uji:
    st.subheader("Input Audio WAV untuk Klasifikasi")

    input_options = ["Unggah File WAV"]
    if hasattr(st, "audio_input"):
        input_options.append("Rekam Langsung via Mikrofon")

    input_mode = st.radio(
        "Pilih Cara Memasukkan Suara:",
        input_options,
        horizontal=True,
    )

    audio_source = None
    source_name = "audio.wav"

    if input_mode == "Unggah File WAV":
        audio_source = st.file_uploader(
            "Pilih atau seret file WAV (perintah YES/NO atau non-perintah seperti batuk/tepuk tangan)",
            type=["wav"],
        )
        if audio_source is not None:
            source_name = audio_source.name
    else:
        audio_source = st.audio_input(
            "Klik ikon mikrofon, ucapkan YES / NO atau suara lain (batuk / tepuk tangan), lalu klik Stop"
        )
        if audio_source is not None:
            source_name = f"mic_{datetime.now().strftime('%H%M%S')}.wav"

    if audio_source is not None:
        try:
            audio_bytes = audio_source.getvalue()
            file_hash = hashlib.md5(audio_bytes).hexdigest()

            st.audio(audio_bytes, format="audio/wav")

            raw_audio, orig_sr = load_audio_bytes(audio_bytes)
            orig_duration = len(raw_audio) / SAMPLE_RATE

            t_start = time.perf_counter()
            segment = preprocess_audio(raw_audio, SAMPLE_RATE)
            features_all, _ = extract_features_from_segment(segment)
            gate = analyze_acoustic_gate(segment)

            selected_idx = active_model["selected"]
            features_sel = features_all[selected_idx]
            features_scaled = active_model["scaler"].transform(
                features_sel.reshape(1, -1)
            )

            probabilities = active_model["model"].predict_proba(features_scaled)[0]
            infer_time_ms = (time.perf_counter() - t_start) * 1000.0

            class_names = active_model["model"].classes_
            sorted_idx = np.argsort(probabilities)[::-1]
            top_class = class_names[sorted_idx[0]]
            top_prob = float(probabilities[sorted_idx[0]])
            second_prob = float(probabilities[sorted_idx[1]])
            prob_margin = top_prob - second_prob

            if use_speech_gate and not gate["is_speech_like"]:
                kategori_embedded = "NON-EMBEDDED"
                final_class = "NON_COMMAND"
                alasan = gate["reason"]
            elif (
                top_class in ["YES", "NO"]
                and top_prob >= confidence_threshold
                and prob_margin >= 0.10
            ):
                kategori_embedded = "EMBEDDED"
                final_class = top_class
                alasan = (
                    f"Perintah suara '{top_class}' terkonfirmasi "
                    f"(keyakinan {top_prob * 100:.1f}%, margin {prob_margin * 100:.1f}%)."
                )
            else:
                kategori_embedded = "NON-EMBEDDED"
                final_class = "NON_COMMAND"
                if top_class == "NON_COMMAND":
                    alasan = "Diklasifikasikan model SVM sebagai NON_COMMAND (bukan perintah YES/NO)."
                else:
                    alasan = (
                        f"Keyakinan tidak mencukupi untuk perintah embedded "
                        f"(tertinggi '{top_class}' {top_prob * 100:.1f}% < ambang {confidence_threshold * 100:.0f}%)."
                    )

            st.divider()
            st.subheader("Hasil Klasifikasi Perintah Embedded")

            if kategori_embedded == "EMBEDDED":
                st.success(f"✅ **STATUS: PERINTAH EMBEDDED — `{final_class}`**")
            else:
                st.warning(f"⛔ **STATUS: NON-EMBEDDED — `{final_class}`**")

            st.write(f"**Keterangan:** {alasan}")

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Kategori Sistem", kategori_embedded)
            r2.metric("Kelas Terdeteksi", final_class)
            r3.metric("Keyakinan SVM", f"{top_prob * 100:.2f}%")
            r4.metric("Waktu Proses", f"{infer_time_ms:.2f} ms")

            st.caption(
                f"Info Audio: SR Asli = {orig_sr} Hz → {SAMPLE_RATE} Hz | "
                f"Durasi Asli = {orig_duration:.2f} dtk → Segmen Aktif = 1.00 dtk | "
                f"Crest Factor = {gate['crest_factor']:.2f} | "
                f"Active Ratio = {gate['active_ratio'] * 100:.1f}% | "
                f"Skor Vokal = {gate['voiced_score']:.2f} | "
                f"Spectral Flatness = {gate['mean_flatness']:.4f}"
            )

            st.subheader(
                "Visualisasi Sinyal Audio (Waveform, Spektrum & Spektrogram)"
            )
            v1, v2, v3 = st.columns(3)

            with v1:
                fig_w, ax_w = plt.subplots(figsize=(5, 3.2))
                t_axis = np.linspace(0, DURATION, len(segment))
                ax_w.plot(t_axis, segment, linewidth=0.8)
                ax_w.set_title("Waveform (Segmen Aktif 1 dtk)")
                ax_w.set_xlabel("Waktu (detik)")
                ax_w.set_ylabel("Amplitudo")
                ax_w.grid(alpha=0.3)
                st.pyplot(fig_w)
                plt.close(fig_w)

            with v2:
                fig_f, ax_f = plt.subplots(figsize=(5, 3.2))
                fft_vals = np.abs(np.fft.rfft(segment))
                freqs = np.fft.rfftfreq(len(segment), d=1.0 / SAMPLE_RATE)
                ax_f.plot(freqs, fft_vals, linewidth=0.8)
                ax_f.set_title("Spektrum Frekuensi (FFT)")
                ax_f.set_xlabel("Frekuensi (Hz)")
                ax_f.set_ylabel("Magnitudo")
                ax_f.grid(alpha=0.3)
                st.pyplot(fig_f)
                plt.close(fig_f)

            with v3:
                fig_s, ax_s = plt.subplots(figsize=(5, 3.2))
                stft_db = librosa.amplitude_to_db(
                    np.abs(librosa.stft(segment, n_fft=512, hop_length=160)),
                    ref=np.max,
                )
                img = ax_s.imshow(
                    stft_db,
                    origin="lower",
                    aspect="auto",
                    cmap="magma",
                    extent=[0, DURATION, 0, SAMPLE_RATE / 2],
                )
                ax_s.set_title("Spektrogram (STFT, dB)")
                ax_s.set_xlabel("Waktu (detik)")
                ax_s.set_ylabel("Frekuensi (Hz)")
                fig_s.colorbar(img, ax=ax_s, format="%+2.0f dB")
                st.pyplot(fig_s)
                plt.close(fig_s)

            col_p, col_feat = st.columns(2)

            with col_p:
                st.subheader("Probabilitas Kelas SVM")
                prob_df = pd.DataFrame(
                    {
                        "Kelas": class_names,
                        "Probabilitas (%)": np.round(probabilities * 100, 2),
                    }
                )
                st.bar_chart(prob_df.set_index("Kelas"))
                st.dataframe(prob_df, use_container_width=True, hide_index=True)

            with col_feat:
                st.subheader(
                    f"Nilai {len(selected_idx)} Fitur Minimum Terpilih"
                )
                feat_df = pd.DataFrame(
                    {
                        "Indeks": selected_idx,
                        "Nama Fitur": [FEATURE_NAMES[i] for i in selected_idx],
                        "Nilai Asli": np.round(features_sel, 4),
                        "Nilai Ternormalisasi": np.round(features_scaled[0], 4),
                    }
                )
                st.dataframe(
                    feat_df, use_container_width=True, hide_index=True, height=320
                )

            st.markdown("#### Kalibrasi Suara Mikrofon (Opsional)")
            st.caption(
                "Simpan audio ini ke kelas sebenarnya jika ingin melatih ulang model dengan variasi suara Anda:"
            )
            cal1, cal2, cal3 = st.columns(3)
            for col_btn, target_cls in [
                (cal1, "YES"),
                (cal2, "NO"),
                (cal3, "NON_COMMAND"),
            ]:
                with col_btn:
                    if st.button(f"➕ Simpan ke {target_cls} & Latih Ulang"):
                        save_dir = os.path.join(CUSTOM_DIR, target_cls)
                        os.makedirs(save_dir, exist_ok=True)
                        safe_name = f"{int(time.time())}_{os.path.basename(source_name)}"
                        save_path = os.path.join(save_dir, safe_name)
                        with open(save_path, "wb") as f:
                            f.write(audio_bytes)
                        st.success(f"Disimpan ke {save_path}. Memperbarui model...")
                        st.cache_resource.clear()
                        st.rerun()

            if "history" not in st.session_state:
                st.session_state.history = []
            if "logged_hashes" not in st.session_state:
                st.session_state.logged_hashes = set()

            run_signature = (
                f"{file_hash}_{len(selected_idx)}_{svm_kernel}_"
                f"{confidence_threshold}_{use_speech_gate}_{use_esc50_neg}"
            )
            if run_signature not in st.session_state.logged_hashes:
                st.session_state.history.append(
                    {
                        "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "Nama File": source_name,
                        "Kategori": kategori_embedded,
                        "Prediksi": final_class,
                        "Keyakinan (%)": round(top_prob * 100, 2),
                        "Fitur Aktif": len(selected_idx),
                        "Latensi (ms)": round(infer_time_ms, 2),
                        "Keterangan": alasan,
                    }
                )
                st.session_state.logged_hashes.add(run_signature)

        except Exception as e:
            st.error(f"Gagal memproses audio: {e}")

# ------------------------------------------
# TAB 2: SELEKSI FITUR & FITUR MINIMUM
# ------------------------------------------
with tab_seleksi:
    st.subheader("Kurva Trade-off: Jumlah Fitur Minimum vs Akurasi")
    sweep_df = pipeline_data["sweep_df"]

    fig_sw, ax_sw = plt.subplots(figsize=(10, 4))
    for col in ["Korelasi", "RF Importance", "Gabungan"]:
        ax_sw.plot(
            sweep_df["Jumlah Fitur"], sweep_df[col], marker="o", label=col
        )
    ax_sw.axvline(
        pipeline_data["k_min_optimal"],
        color="red",
        linestyle="--",
        label=f"Fitur Minimum Optimal (k={pipeline_data['k_min_optimal']})",
    )
    ax_sw.set_title("Pengaruh Jumlah Fitur MFCC terhadap Akurasi SVM RBF")
    ax_sw.set_xlabel("Jumlah Fitur Terpilih (k)")
    ax_sw.set_ylabel("Akurasi Uji (%)")
    ax_sw.legend()
    ax_sw.grid(alpha=0.3)
    st.pyplot(fig_sw)
    plt.close(fig_sw)

    st.dataframe(sweep_df, use_container_width=True, hide_index=True)

    st.subheader("Skor Peringkat 80 Fitur MFCC")
    t_corr, t_imp = st.tabs(["Korelasi Fitur", "Random Forest Importance"])

    with t_corr:
        fig_c, ax_c = plt.subplots(figsize=(10, 3.5))
        ax_c.bar(range(len(FEATURE_NAMES)), pipeline_data["correlations"])
        ax_c.set_title("Korelasi Absolut Maksimum Fitur MFCC terhadap Kelas")
        ax_c.set_xlabel("Indeks Fitur (0–79)")
        ax_c.set_ylabel("Korelasi Absolut")
        st.pyplot(fig_c)
        plt.close(fig_c)

    with t_imp:
        fig_i, ax_i = plt.subplots(figsize=(10, 3.5))
        ax_i.bar(range(len(FEATURE_NAMES)), pipeline_data["importance"])
        ax_i.set_title("Random Forest Feature Importance")
        ax_i.set_xlabel("Indeks Fitur (0–79)")
        ax_i.set_ylabel("Importance")
        st.pyplot(fig_i)
        plt.close(fig_i)

# ------------------------------------------
# TAB 3: EVALUASI MODEL & CONFUSION MATRIX
# ------------------------------------------
with tab_evaluasi:
    c_cm, c_rep = st.columns([1, 1.2])

    with c_cm:
        st.subheader("Confusion Matrix (Data Uji)")
        cm = active_model["confusion_matrix"]
        fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.5))
        im = ax_cm.imshow(cm, cmap="Blues")
        ax_cm.set_xticks(range(len(CLASSES)))
        ax_cm.set_yticks(range(len(CLASSES)))
        ax_cm.set_xticklabels(CLASSES)
        ax_cm.set_yticklabels(CLASSES)
        ax_cm.set_xlabel("Prediksi")
        ax_cm.set_ylabel("Aktual")
        ax_cm.set_title(
            f"Confusion Matrix ({len(active_model['selected'])} Fitur, SVM {svm_kernel.upper()})"
        )

        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax_cm.text(j, i, cm[i, j], ha="center", va="center")

        fig_cm.colorbar(im, ax=ax_cm)
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    with c_rep:
        st.subheader("Perbandingan Model & Parameter (Wajib Eksperimen)")
        st.dataframe(
            active_model["comparison_df"],
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Metrik Evaluasi per Kelas")
        rep_rows = []
        for cls in CLASSES:
            r = active_model["report"][cls]
            rep_rows.append(
                {
                    "Kelas": cls,
                    "Precision": round(r["precision"], 4),
                    "Recall": round(r["recall"], 4),
                    "F1-Score": round(r["f1-score"], 4),
                    "Support": int(r["support"]),
                }
            )
        st.dataframe(
            pd.DataFrame(rep_rows), use_container_width=True, hide_index=True
        )

# ------------------------------------------
# TAB 4: HISTORI PENGUJIAN & EKSPOR LAPORAN
# ------------------------------------------
with tab_riwayat:
    st.subheader("Histori Pengujian & Ekspor Laporan")

    if "history" in st.session_state and st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)

        csv_data = history_df.to_csv(index=False).encode("utf-8")
        summary_txt = (
            f"LAPORAN PROYEK MATEMATIKA 3 - NRP 23\n"
            f"Judul: Seleksi Fitur Audio untuk Klasifikasi Perintah Embedded\n"
            f"Metode Seleksi: {selection_method} | Fitur Minimum Aktif: {len(active_model['selected'])}/80\n"
            f"Kernel SVM: {svm_kernel.upper()} | Akurasi Uji: {active_model['accuracy']*100:.2f}%\n"
            f"Fitur Minimum Optimal Otomatis: {pipeline_data['k_min_optimal']} fitur\n\n"
            f"Riwayat Pengujian:\n{history_df.to_string(index=False)}\n"
        ).encode("utf-8")

        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button(
                "📥 Download Histori CSV",
                data=csv_data,
                file_name="laporan_pengujian_nrp23.csv",
                mime="text/csv",
            )
        with d2:
            st.download_button(
                "📄 Download Ringkasan Laporan TXT",
                data=summary_txt,
                file_name="ringkasan_eksperimen_nrp23.txt",
                mime="text/plain",
            )
        with d3:
            if st.button("🗑️ Hapus Riwayat"):
                st.session_state.history = []
                st.session_state.logged_hashes = set()
                st.rerun()
    else:
        st.info(
            "Belum ada histori pengujian. Silakan unggah file WAV atau rekam langsung di tab Uji Audio."
        )

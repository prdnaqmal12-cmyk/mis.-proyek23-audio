
import os
import io
import zipfile
import tempfile
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import librosa
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")

# ==========================================
# KONFIGURASI
# ==========================================

st.set_page_config(
    page_title="Audio Command Detection",
    page_icon="🎙️",
    layout="wide"
)

SAMPLE_RATE = 16000
DURATION = 1.0
N_MFCC = 20
CONFIDENCE_THRESHOLD = 0.65

CLASSES = ["NO", "NON_COMMAND", "YES"]

st.title("🎙️ Audio Command Detection")
st.caption(
    "Proyek Matematika 3 | NRP 23 | D4 Teknik Elektronika"
)

st.markdown("""
Aplikasi klasifikasi suara untuk mendeteksi perintah suara
**YES** dan **NO** menggunakan MFCC, seleksi fitur,
dan Support Vector Machine (SVM).
""")

# ==========================================
# EKSTRAKSI FITUR MFCC
# ==========================================

def extract_features(audio, sr=SAMPLE_RATE):

    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if sr != SAMPLE_RATE:
        audio = librosa.resample(
            audio,
            orig_sr=sr,
            target_sr=SAMPLE_RATE
        )

    target_length = int(SAMPLE_RATE * DURATION)

    if len(audio) < target_length:
        audio = np.pad(
            audio,
            (0, target_length - len(audio))
        )
    else:
        audio = audio[:target_length]

    if np.max(np.abs(audio)) < 0.001:
        raise ValueError("Audio terlalu hening.")

    audio = audio / (np.max(np.abs(audio)) + 1e-8)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=512,
        hop_length=160
    )

    delta = librosa.feature.delta(mfcc)

    features = np.concatenate([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(delta, axis=1),
        np.std(delta, axis=1)
    ])

    return features


# ==========================================
# MEMUAT DATASET TENSORFLOW SPEECH COMMANDS
# ==========================================

@st.cache_data(show_spinner=False)
def load_speech_commands(limit=500):

    import tensorflow_datasets as tfds

    dataset, info = tfds.load(
        "speech_commands",
        split="train",
        with_info=True,
        as_supervised=True
    )

    label_names = info.features["label"].names

    samples = {
        "yes": [],
        "no": [],
        "negative": []
    }

    counts = {
        "yes": 0,
        "no": 0,
        "negative": 0
    }

    for audio, label in tfds.as_numpy(dataset):

        label_name = label_names[int(label)].lower()

        if label_name == "yes":
            target = "yes"
        elif label_name == "no":
            target = "no"
        else:
            target = "negative"

        if counts[target] >= limit:
            continue

        try:
            features = extract_features(audio)
            samples[target].append(features)
            counts[target] += 1
        except Exception:
            continue

        if all(v >= limit for v in counts.values()):
            break

    return samples


# ==========================================
# MEMUAT SUARA NEGATIF TAMBAHAN
# ==========================================

def load_custom_negative(folder):

    samples = []

    if not os.path.exists(folder):
        return samples

    for root, dirs, files in os.walk(folder):

        for file in files:

            if not file.lower().endswith(".wav"):
                continue

            path = os.path.join(root, file)

            try:
                audio, sr = librosa.load(
                    path,
                    sr=SAMPLE_RATE,
                    mono=True
                )

                features = extract_features(audio, sr)
                samples.append(features)

            except Exception:
                continue

    return samples


# ==========================================
# SELEKSI FITUR
# KORELASI + RANDOM FOREST IMPORTANCE
# ==========================================

def select_features(X, y):

    # Korelasi setiap fitur dengan target YES/NO
    binary_target = (y != "NON_COMMAND").astype(int)

    correlations = []

    for i in range(X.shape[1]):

        if np.std(X[:, i]) == 0:
            correlations.append(0)
        else:
            corr = np.corrcoef(
                X[:, i],
                binary_target
            )[0, 1]

            correlations.append(
                abs(corr) if np.isfinite(corr) else 0
            )

    correlations = np.array(correlations)

    # Feature Importance menggunakan Random Forest
    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    )

    rf.fit(X, y)

    importance = rf.feature_importances_

    # Ambil 20 fitur terbaik dari masing-masing metode
    k = min(20, X.shape[1])

    corr_indices = np.argsort(correlations)[-k:]
    importance_indices = np.argsort(importance)[-k:]

    selected = np.unique(
        np.concatenate([
            corr_indices,
            importance_indices
        ])
    )

    return selected, correlations, importance


# ==========================================
# TRAINING MODEL SVM
# ==========================================

@st.cache_resource(show_spinner="Melatih model audio...")
def train_model(use_custom=True):

    data = load_speech_commands(limit=500)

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

    custom_counts = 0

    if use_custom:

        negative_folder = "data/negative"

        custom = load_custom_negative(negative_folder)

        for features in custom:
            X.append(features)
            y.append("NON_COMMAND")

        custom_counts = len(custom)

    X = np.array(X)
    y = np.array(y)

    if len(X) == 0:
        raise ValueError("Dataset tidak ditemukan.")

    for cls in CLASSES:
        if np.sum(y == cls) < 2:
            raise ValueError(
                f"Data kelas {cls} tidak mencukupi."
            )

    # Pembagian data training dan testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Seleksi fitur hanya dari data training
    selected, correlations, importance = select_features(
        X_train,
        y_train
    )

    X_train = X_train[:, selected]
    X_test = X_test[:, selected]

    # Normalisasi
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Model SVM
    model = SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        probability=True,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=CLASSES
    )

    report = classification_report(
        y_test,
        predictions,
        labels=CLASSES,
        zero_division=0,
        output_dict=True
    )

    return {
        "model": model,
        "scaler": scaler,
        "selected": selected,
        "accuracy": accuracy,
        "confusion_matrix": cm,
        "report": report,
        "correlations": correlations,
        "importance": importance,
        "feature_count": len(selected),
        "dataset_counts": {
            "YES": len(data["yes"]),
            "NO": len(data["no"]),
            "NON_COMMAND": len(data["negative"]) + custom_counts
        },
        "test_data": (y_test, predictions)
    }


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.header("⚙️ Pengaturan")

st.sidebar.write("Metode klasifikasi:")

st.sidebar.info("""
- MFCC
- Korelasi fitur
- Random Forest Importance
- SVM RBF
""")

st.sidebar.write(
    f"Ambang keyakinan: {CONFIDENCE_THRESHOLD * 100:.0f}%"
)

# ==========================================
# TRAINING
# ==========================================

try:

    results = train_model()

    model = results["model"]
    scaler = results["scaler"]
    selected = results["selected"]

except Exception as e:

    st.error(f"Gagal memuat atau melatih model: {e}")

    st.warning("""
    Pastikan TensorFlow Datasets sudah terpasang dan
    dataset dapat diunduh. Periksa juga folder
    data/negative untuk data suara tambahan.
    """)

    st.stop()


# ==========================================
# INFORMASI MODEL
# ==========================================

st.subheader("📊 Informasi Model")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Akurasi",
    f"{results['accuracy'] * 100:.2f}%"
)

c2.metric(
    "Fitur Terpilih",
    results["feature_count"]
)

c3.metric(
    "Data YES",
    results["dataset_counts"]["YES"]
)

c4.metric(
    "Data NO",
    results["dataset_counts"]["NO"]
)

st.caption(
    f"Data NON_COMMAND: "
    f"{results['dataset_counts']['NON_COMMAND']}"
)

# ==========================================
# VISUALISASI SELEKSI FITUR
# ==========================================

st.subheader("🔬 Seleksi Fitur")

tab1, tab2 = st.tabs([
    "Korelasi",
    "Feature Importance"
])

with tab1:

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.bar(
        range(len(results["correlations"])),
        results["correlations"]
    )

    ax.set_title("Nilai Korelasi Fitur MFCC")
    ax.set_xlabel("Indeks Fitur")
    ax.set_ylabel("Korelasi Absolut")

    st.pyplot(fig)
    plt.close(fig)

with tab2:

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.bar(
        range(len(results["importance"])),
        results["importance"]
    )

    ax.set_title("Random Forest Feature Importance")
    ax.set_xlabel("Indeks Fitur")
    ax.set_ylabel("Importance")

    st.pyplot(fig)
    plt.close(fig)


# ==========================================
# CONFUSION MATRIX
# ==========================================

st.subheader("📈 Evaluasi Confusion Matrix")

fig, ax = plt.subplots(figsize=(6, 5))

im = ax.imshow(
    results["confusion_matrix"],
    cmap="Blues"
)

ax.set_xticks(range(len(CLASSES)))
ax.set_yticks(range(len(CLASSES)))

ax.set_xticklabels(CLASSES)
ax.set_yticklabels(CLASSES)

ax.set_xlabel("Prediksi")
ax.set_ylabel("Aktual")
ax.set_title("Confusion Matrix")

for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):

        ax.text(
            j,
            i,
            results["confusion_matrix"][i, j],
            ha="center",
            va="center"
        )

fig.colorbar(im, ax=ax)

st.pyplot(fig)
plt.close(fig)

# ==========================================
# UPLOAD AUDIO
# ==========================================

st.divider()

st.subheader("🎤 Pengujian Deteksi Suara")

uploaded_file = st.file_uploader(
    "Upload file audio WAV",
    type=["wav"]
)

if uploaded_file is not None:

    try:

        audio_bytes = uploaded_file.read()

        audio, sr = librosa.load(
            io.BytesIO(audio_bytes),
            sr=SAMPLE_RATE,
            mono=True
        )

        st.audio(audio_bytes, format="audio/wav")

        features = extract_features(audio, sr)

        # Seleksi fitur yang sama dengan training
        features = features[selected]

        features = scaler.transform(
            features.reshape(1, -1)
        )

        probabilities = model.predict_proba(features)[0]

        class_names = model.classes_

        best_index = np.argmax(probabilities)

        prediction = class_names[best_index]

        confidence = probabilities[best_index]

        st.subheader("Hasil Deteksi")

        if (
            prediction in ["YES", "NO"]
            and confidence >= CONFIDENCE_THRESHOLD
        ):

            st.success(
                f"✅ TERDETEKSI: {prediction}"
            )

            st.metric(
                "Tingkat Keyakinan",
                f"{confidence * 100:.2f}%"
            )

            final_result = prediction
            status = "TERDETEKSI"

        else:

            st.error(
                "❌ TIDAK TERDETEKSI"
            )

            st.write(
                "Audio bukan perintah YES atau NO "
                "yang dapat diterima."
            )

            final_result = "NON_COMMAND"
            status = "TIDAK TERDETEKSI"

        # ==================================
        # DETAIL PROBABILITAS
        # ==================================

        st.subheader("Probabilitas Klasifikasi")

        probability_df = pd.DataFrame({
            "Kelas": class_names,
            "Probabilitas": probabilities
        })

        st.bar_chart(
            probability_df.set_index("Kelas")
        )

        st.dataframe(
            probability_df,
            use_container_width=True,
            hide_index=True
        )

        # ==================================
        # RIWAYAT DETEKSI
        # ==================================

        if "history" not in st.session_state:
            st.session_state.history = []

        st.session_state.history.append({
            "Nama File": uploaded_file.name,
            "Hasil": final_result,
            "Status": status,
            "Keyakinan (%)": round(
                float(confidence * 100), 2
            )
        })

    except Exception as e:

        st.error(f"Gagal memproses audio: {e}")

# ==========================================
# RIWAYAT
# ==========================================

st.divider()

st.subheader("📋 Riwayat Deteksi")

if (
    "history" in st.session_state
    and st.session_state.history
):

    history_df = pd.DataFrame(
        st.session_state.history
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )

    csv = history_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "📥 Download Laporan CSV",
        data=csv,
        file_name="laporan_deteksi_audio.csv",
        mime="text/csv"
    )

    if st.button("Hapus Riwayat"):
        st.session_state.history = []
        st.rerun()

else:

    st.info("Belum ada riwayat pengujian.")

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption("""
Proyek Matematika 3 | D4 Teknik Elektronika

Metode: MFCC + Correlation + Feature Importance + SVM
""")

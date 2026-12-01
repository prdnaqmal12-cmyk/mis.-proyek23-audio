# ============================================================
# PROYEK 23 - SELEKSI FITUR AUDIO UNTUK KLASIFIKASI PERINTAH EMBEDDED
# Dashboard Streamlit
# ============================================================

import io
import zipfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import librosa
import pywt

from scipy.stats import f_oneway
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")

# ---------------------- KONFIGURASI --------------------------
TARGET_SR = 16000
N_MFCC = 13
FRAME_LENGTH = 400       # 25 ms pada 16 kHz
HOP_LENGTH = 160          # 10 ms pada 16 kHz

st.set_page_config(
    page_title="Proyek 23 - Klasifikasi Perintah Audio",
    page_icon="🎙️",
    layout="wide"
)

# ---------------------- FUNGSI AUDIO -------------------------
def read_wav_bytes(file_bytes):
    """Membaca audio dari bytes, mengubahnya menjadi mono dan 16 kHz."""
    audio, sr = librosa.load(io.BytesIO(file_bytes), sr=None, mono=False)

    if audio.ndim == 2:
        # Bentuk librosa untuk audio stereo: (kanal, sampel)
        audio = np.mean(audio, axis=0)

    audio = np.asarray(audio, dtype=np.float32)

    if audio.size == 0:
        raise ValueError("Audio kosong.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio mengandung nilai tidak valid.")

    if sr != TARGET_SR:
        audio = librosa.resample(
            audio, orig_sr=sr, target_sr=TARGET_SR
        )
        sr = TARGET_SR

    # Normalisasi aman agar amplitudo tidak terlalu besar
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak

    return audio, sr


def split_audio(audio, sr=TARGET_SR, duration=1.0):
    """Memotong audio menjadi frame berdurasi tetap."""
    frame_size = int(sr * duration)

    if len(audio) < frame_size:
        audio = np.pad(audio, (0, frame_size - len(audio)))

    frames = []
    for start in range(0, len(audio) - frame_size + 1, frame_size):
        frames.append(audio[start:start + frame_size])

    return frames if frames else [audio[:frame_size]]


def extract_features(frame, sr=TARGET_SR):
    """Mengambil fitur MFCC, ZCR, RMS, centroid, dan wavelet."""
    frame = np.asarray(frame, dtype=np.float32)

    if len(frame) < 512:
        frame = np.pad(frame, (0, 512 - len(frame)))

    mfcc = librosa.feature.mfcc(
        y=frame, sr=sr, n_mfcc=N_MFCC,
        n_fft=512, hop_length=160
    )
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    zcr = float(np.mean(librosa.feature.zero_crossing_rate(frame)))
    rms = float(np.mean(librosa.feature.rms(y=frame)))
    centroid = float(np.mean(
        librosa.feature.spectral_centroid(y=frame, sr=sr)
    ))

    # Fitur wavelet Haar
    coeffs = pywt.wavedec(frame, "haar", level=3)
    wavelet_energy = np.array([
        np.mean(np.square(c)) for c in coeffs
    ], dtype=float)

    values = np.concatenate([
        mfcc_mean, mfcc_std,
        np.array([zcr, rms, centroid]),
        wavelet_energy
    ])

    return values


FEATURE_NAMES = (
    [f"MFCC_{i+1}_mean" for i in range(N_MFCC)] +
    [f"MFCC_{i+1}_std" for i in range(N_MFCC)] +
    ["ZCR", "RMS", "Spectral_Centroid"] +
    [f"Haar_Energy_{i+1}" for i in range(4)]
)


def add_audio_to_records(records, file_name, file_bytes, label):
    """Ekstrak satu audio dan masukkan setiap segmennya ke data."""
    audio, sr = read_wav_bytes(file_bytes)
    frames = split_audio(audio, sr=sr, duration=1.0)

    for index, frame in enumerate(frames):
        features = extract_features(frame, sr)
        row = dict(zip(FEATURE_NAMES, features))
        row["label"] = str(label)
        row["source_file"] = file_name
        row["segment"] = index + 1
        records.append(row)


def collect_uploaded_data(uploaded_files, zip_files):
    """
    Aturan label:
    - File WAV biasa: label diambil dari bagian nama sebelum underscore.
      Contoh: yes_001.wav -> yes.
    - ZIP: label diambil dari nama folder induk.
      Contoh: yes/abc.wav -> yes.
    """
    records = []
    errors = []

    for uploaded in uploaded_files or []:
        name = Path(uploaded.name).name
        label = Path(name).stem.split("_")[0].strip()

        try:
            add_audio_to_records(
                records, name, uploaded.getvalue(), label
            )
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    for uploaded_zip in zip_files or []:
        try:
            with zipfile.ZipFile(io.BytesIO(uploaded_zip.getvalue())) as archive:
                for member in archive.namelist():
                    path = Path(member)

                    if path.is_dir() or path.suffix.lower() != ".wav":
                        continue

                    parts = path.parts
                    if len(parts) >= 2:
                        label = parts[-2]
                    else:
                        label = path.stem.split("_")[0]

                    try:
                        add_audio_to_records(
                            records, path.name, archive.read(member), label
                        )
                    except Exception as exc:
                        errors.append(f"{member}: {exc}")
        except Exception as exc:
            errors.append(f"ZIP {uploaded_zip.name}: {exc}")

    return pd.DataFrame(records), errors


# ---------------------- SIDEBAR ------------------------------
st.sidebar.title("🎛️ Pengaturan")
st.sidebar.write("Proyek 23 — Seleksi Fitur Audio")
test_size = st.sidebar.slider(
    "Persentase data pengujian (%)", 10, 40, 20, 5
)
top_k = st.sidebar.slider(
    "Jumlah fitur yang dipakai", 2, len(FEATURE_NAMES),
    min(15, len(FEATURE_NAMES))
)
correlation_limit = st.sidebar.slider(
    "Batas korelasi fitur", 0.70, 0.99, 0.95, 0.01
)

# ---------------------- JUDUL -------------------------------
st.title("🎙️ Seleksi Fitur Audio untuk Klasifikasi Perintah Embedded")
st.caption(
    "Proyek 23 | Matematika 3 | D4 Teknik Elektronika"
)
st.info(
    "Aplikasi ini merupakan prototipe pembelajaran. "
    "Hasil prediksi belum dapat dianggap sebagai sertifikasi "
    "atau jaminan kinerja perangkat embedded."
)

# ---------------------- INPUT DATA ---------------------------
tab_data, tab_features, tab_model, tab_predict, tab_report = st.tabs([
    "1. Dataset Audio",
    "2. Ekstraksi & Seleksi Fitur",
    "3. Pelatihan & Evaluasi",
    "4. Prediksi Audio",
    "5. Laporan"
])

with tab_data:
    st.subheader("Masukkan dataset suara")
    st.write(
        "Unggah beberapa WAV. Untuk file WAV satuan, nama file menjadi label "
        "dengan aturan bagian sebelum underscore, misalnya `yes_001.wav`. "
        "Atau unggah ZIP dengan susunan folder per kelas, misalnya "
        "`yes/file.wav` dan `no/file.wav`."
    )

    wav_uploads = st.file_uploader(
        "Unggah file WAV", type=["wav"],
        accept_multiple_files=True, key="wav_uploads"
    )
    zip_uploads = st.file_uploader(
        "Atau unggah ZIP dataset", type=["zip"],
        accept_multiple_files=True, key="zip_uploads"
    )

    if st.button("Muat dan proses dataset", type="primary"):
        with st.spinner("Membaca audio dan mengambil fitur..."):
            df, errors = collect_uploaded_data(wav_uploads, zip_uploads)
            st.session_state["dataset"] = df
            st.session_state["load_errors"] = errors
            st.session_state.pop("trained_model", None)

    dataset = st.session_state.get("dataset", pd.DataFrame())

    if not dataset.empty:
        st.success("Dataset berhasil diproses.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Jumlah segmen audio", len(dataset))
        c2.metric("Jumlah kelas", dataset["label"].nunique())
        c3.metric("Jumlah fitur awal", len(FEATURE_NAMES))

        st.write("Jumlah data setiap kelas:")
        st.bar_chart(dataset["label"].value_counts())
        st.write("Contoh data fitur:")
        st.dataframe(dataset.head(10), use_container_width=True)
    else:
        st.warning("Dataset belum dimuat. Silakan unggah WAV atau ZIP.")

    for error in st.session_state.get("load_errors", []):
        st.warning(error)

    st.markdown(
        "**Sumber dataset yang disarankan:** "
        "[Google Speech Commands / TensorFlow Datasets]"
        "(https://www.tensorflow.org/datasets/catalog/speech_commands). "
        "Periksa lisensi, kelas, serta pembagian train/test sebelum digunakan."
    )

# ---------------------- FEATURE SELECTION --------------------
with tab_features:
    st.subheader("Ekstraksi dan seleksi fitur")
    dataset = st.session_state.get("dataset", pd.DataFrame())

    if dataset.empty:
        st.warning("Muat dataset di tab 1 terlebih dahulu.")
    elif dataset["label"].nunique() < 2:
        st.warning("Minimal harus ada dua kelas suara untuk seleksi fitur.")
    else:
        feature_df = dataset[FEATURE_NAMES].replace(
            [np.inf, -np.inf], np.nan
        ).fillna(0)

        labels = dataset["label"].astype(str)
        encoded = LabelEncoder().fit_transform(labels)

        # Skor ANOVA F dan mutual information
        f_scores, _ = f_classif(feature_df, encoded)
        f_scores = np.nan_to_num(f_scores, nan=0.0, posinf=0.0)
        mi_scores = mutual_info_classif(
            feature_df, encoded, random_state=42
        )

        # Importance Random Forest
        rf = RandomForestClassifier(
            n_estimators=200, random_state=42,
            class_weight="balanced"
        )
        rf.fit(feature_df, labels)
        rf_scores = rf.feature_importances_

        ranking = pd.DataFrame({
            "Fitur": FEATURE_NAMES,
            "ANOVA_F": f_scores,
            "Mutual_Information": mi_scores,
            "Random_Forest_Importance": rf_scores
        }).sort_values(
            "Random_Forest_Importance", ascending=False
        )

        # Buang fitur yang terlalu berkorelasi; pertahankan skor RF tertinggi
        ordered_features = ranking["Fitur"].tolist()
        corr = feature_df[ordered_features].corr().abs()
        kept = []

        for feature in ordered_features:
            if not kept:
                kept.append(feature)
                continue
            if all(corr.loc[feature, previous] < correlation_limit
                   for previous in kept):
                kept.append(feature)

        selected = kept[:min(top_k, len(kept))]
        st.session_state["selected_features"] = selected
        st.session_state["feature_ranking"] = ranking

        left, right = st.columns(2)
        left.metric("Jumlah fitur awal", len(FEATURE_NAMES))
        right.metric("Fitur setelah seleksi", len(selected))

        st.write("Peringkat fitur:")
        st.dataframe(ranking, use_container_width=True)

        st.write("Fitur terpilih:")
        st.write(", ".join(selected))

        chart_data = ranking.set_index("Fitur")[
            "Random_Forest_Importance"
        ].head(15)
        st.bar_chart(chart_data)

        st.caption(
            "ANOVA F dan Mutual Information mengukur hubungan fitur dengan "
            "kelas. Random Forest memberi skor kepentingan fitur. "
            "Korelasi digunakan untuk mengurangi fitur yang terlalu mirip."
        )

# ---------------------- TRAIN & EVALUATE ---------------------
with tab_model:
    st.subheader("Pelatihan model SVM dan evaluasi")
    dataset = st.session_state.get("dataset", pd.DataFrame())
    selected = st.session_state.get("selected_features", [])

    if dataset.empty:
        st.warning("Muat dataset di tab 1 terlebih dahulu.")
    elif not selected:
        st.warning("Lakukan seleksi fitur di tab 2 terlebih dahulu.")
    elif dataset["label"].nunique() < 2:
        st.warning("Dataset harus memiliki minimal dua kelas.")
    else:
        counts = dataset["label"].value_counts()
        usable = counts[counts >= 2].index
        model_df = dataset[dataset["label"].isin(usable)].copy()

        if model_df["label"].nunique() < 2:
            st.error("Setiap kelas perlu minimal dua segmen audio.")
        else:
            X = model_df[selected].replace(
                [np.inf, -np.inf], np.nan
            ).fillna(0)
            y = model_df["label"].astype(str)

            if st.button("Latih dan uji model SVM", type="primary"):
                try:
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=test_size / 100,
                        random_state=42, stratify=y
                    )

                    model = Pipeline([
                        ("scaler", StandardScaler()),
                        ("svm", SVC(
                            kernel="rbf", C=10, gamma="scale",
                            probability=True, class_weight="balanced"
                        ))
                    ])
                    model.fit(X_train, y_train)
                    predictions = model.predict(X_test)
                    accuracy = accuracy_score(y_test, predictions)

                    st.session_state["trained_model"] = model
                    st.session_state["model_features"] = selected
                    st.session_state["accuracy"] = accuracy
                    st.session_state["y_test"] = y_test
                    st.session_state["predictions"] = predictions
                    st.session_state["class_names"] = sorted(y.unique())
                    st.session_state["report"] = classification_report(
                        y_test, predictions, output_dict=True,
                        zero_division=0
                    )
                    st.success("Model selesai dilatih dan diuji.")
                except Exception as exc:
                    st.error(f"Pelatihan gagal: {exc}")

            if "trained_model" in st.session_state:
                accuracy = st.session_state["accuracy"]
                st.metric("Akurasi data pengujian", f"{accuracy*100:.2f}%")

                y_test = st.session_state["y_test"]
                predictions = st.session_state["predictions"]
                labels_order = sorted(set(y_test) | set(predictions))

                fig, ax = plt.subplots(figsize=(8, 6))
                ConfusionMatrixDisplay.from_predictions(
                    y_test, predictions,
                    labels=labels_order,
                    display_labels=labels_order,
                    cmap="Blues", ax=ax, xticks_rotation=45
                )
                ax.set_title("Confusion Matrix")
                st.pyplot(fig)
                plt.close(fig)

                report_df = pd.DataFrame(
                    st.session_state["report"]
                ).transpose()
                st.write("Laporan klasifikasi:")
                st.dataframe(report_df, use_container_width=True)

                st.caption(
                    "Akurasi dihitung dari data uji yang dipisahkan dari data "
                    "latih. Hasil dapat berubah jika dataset atau pembagian "
                    "data berubah."
                )

# ---------------------- PREDICTION ---------------------------
with tab_predict:
    st.subheader("Prediksi audio baru")
    model = st.session_state.get("trained_model")
    selected = st.session_state.get("model_features", [])

    if model is None:
        st.warning("Latih model di tab 3 terlebih dahulu.")
    else:
        predict_file = st.file_uploader(
            "Unggah audio WAV yang ingin dikenali",
            type=["wav"], key="predict_wav"
        )

        if predict_file is not None and st.button("Prediksi suara"):
            try:
                audio, sr = read_wav_bytes(predict_file.getvalue())
                frames = split_audio(audio, sr, duration=1.0)
                vectors = np.array([
                    extract_features(frame, sr) for frame in frames
                ])
                feature_positions = [
                    FEATURE_NAMES.index(name) for name in selected
                ]
                X_new = vectors[:, feature_positions]
                probabilities = model.predict_proba(X_new)
                classes = model.named_steps["svm"].classes_

                # Gabungkan peluang antarsegmen
                mean_prob = probabilities.mean(axis=0)
                best_index = int(np.argmax(mean_prob))
                best_label = classes[best_index]
                confidence = float(mean_prob[best_index])

                st.metric("Prediksi perintah", str(best_label))
                st.metric("Tingkat keyakinan model", f"{confidence*100:.1f}%")

                if confidence < 0.50:
                    st.warning(
                        "Keyakinan masih rendah. Suara mungkin tidak jelas "
                        "atau tidak termasuk kelas yang dilatih."
                    )
                else:
                    st.success(f"Suara paling mirip dengan kelas: {best_label}")

                probability_df = pd.DataFrame({
                    "Kelas": classes,
                    "Probabilitas": mean_prob
                }).set_index("Kelas")
                st.bar_chart(probability_df)

                history = st.session_state.get("history", [])
                history.append({
                    "Nama file": predict_file.name,
                    "Prediksi": str(best_label),
                    "Keyakinan": confidence
                })
                st.session_state["history"] = history

            except Exception as exc:
                st.error(f"Audio tidak dapat diprediksi: {exc}")

# ---------------------- REPORT / EXPORT ----------------------
with tab_report:
    st.subheader("Histori dan ekspor laporan")
    history = st.session_state.get("history", [])

    if history:
        history_df = pd.DataFrame(history)
        st.dataframe(history_df, use_container_width=True)
        st.download_button(
            "Unduh histori prediksi (CSV)",
            data=history_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="histori_prediksi_proyek23.csv",
            mime="text/csv"
        )
    else:
        st.info("Belum ada histori prediksi.")

    ranking = st.session_state.get("feature_ranking")
    if ranking is not None:
        st.download_button(
            "Unduh peringkat fitur (CSV)",
            data=ranking.to_csv(index=False).encode("utf-8-sig"),
            file_name="peringkat_fitur_proyek23.csv",
            mime="text/csv"
        )

    if "accuracy" in st.session_state:
        summary = pd.DataFrame([{
            "Akurasi": st.session_state["accuracy"],
            "Jumlah fitur": len(st.session_state.get("model_features", [])),
            "Fitur terpilih": ", ".join(
                st.session_state.get("model_features", [])
            )
        }])
        st.download_button(
            "Unduh ringkasan evaluasi (CSV)",
            data=summary.to_csv(index=False).encode("utf-8-sig"),
            file_name="evaluasi_model_proyek23.csv",
            mime="text/csv"
        )

st.divider()
st.caption(
    "Catatan: gunakan data uji yang terpisah dan cukup banyak. "
    "Untuk evaluasi penelitian, hindari menempatkan segmen dari rekaman "
    "yang sama sekaligus di data latih dan data uji karena dapat membuat "
    "akurasi terlihat lebih tinggi dari kemampuan sebenarnya."
)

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

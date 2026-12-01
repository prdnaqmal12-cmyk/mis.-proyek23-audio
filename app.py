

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

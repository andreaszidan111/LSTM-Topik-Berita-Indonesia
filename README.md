---
title: Klasifikasi Topik Berita Indonesia LSTM
emoji: 📰
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Klasifikasi Topik Berita Berbahasa Indonesia Menggunakan LSTM

Aplikasi web interaktif berbasis **Streamlit** dan **Deep Learning Long Short-Term Memory (LSTM)** untuk mengklasifikasikan topik berita berbahasa Indonesia secara otomatis ke dalam kategori yang tersedia pada model terlatih.

## Deskripsi Aplikasi

Aplikasi ini mengintegrasikan model LSTM hasil training dari notebook penelitian (`Final_Klasifikasi_Topik_Berita_LSTM_Random_Oversampling_Semua_Kategori.ipynb`) ke dalam antarmuka web yang mudah digunakan. Pengguna dapat memasukkan teks berita berbahasa Indonesia, menjalankan klasifikasi tanpa proses training ulang, dan melihat kategori prediksi utama beserta probabilitas seluruh kategori yang diurutkan dari yang tertinggi hingga terendah.

> **Catatan:** Hasil klasifikasi merupakan **prediksi model probabilistik**, bukan keputusan yang selalu benar.

## Tujuan Penelitian

Membangun sistem klasifikasi topik berita berbahasa Indonesia secara otomatis menggunakan arsitektur **Long Short-Term Memory (LSTM)** dengan penanganan ketidakseimbangan kelas melalui **Random Oversampling** pada data training saja, serta menghadirkan model tersebut ke dalam aplikasi web yang siap diakses secara publik.

## Algoritma dan Metodologi

1. **Pembersihan Dataset (Notebook)**:
   - Dataset awal berjumlah **8.754** artikel berita berbahasa Indonesia.
   - Penghapusan duplikasi pasangan teks-label identik (**283** baris) dan teks dengan label bertentangan (**5** baris), menyisakan **8.466** data bersih pada 5 kategori (`bisnis`, `bola`, `news`, `otomotif`, `tekno`).
2. **Pembagian Data**:
   - Stratified split **80% pengembangan** dan **20% test set** (`1.694` sampel).
   - Dari data pengembangan, **10%** dipisahkan sebagai validation set (`678` sampel) dan **90%** sebagai training set (`6.094` sampel).
3. **Data Balancing**:
   - **Random Oversampling (ROS)** diterapkan **hanya pada training set** sehingga tiap kelas training berjumlah `2.113` sampel (total `10.565` sampel training). Validation dan test tetap pada distribusi alaminya.
4. **Representasi Teks**:
   - `Tokenizer` (`MAX_VOCAB = 15.000`, `oov_token='<OOV>'`) di-fit hanya pada teks training.
   - Panjang sequence `MAX_LEN = 220` (berdasarkan persentil ke-90 panjang token training = 213, dibulatkan ke kelipatan 10) dengan `padding='post'` dan `truncating='post'`.

## Tahapan Preprocessing

Fungsi preprocessing pada `preprocessing.py` identik dengan notebook:

1. **Case folding**: mengubah seluruh karakter menjadi huruf kecil (`casefold()`).
2. **Text cleaning**: menghapus tag HTML, URL, alamat email, karakter whitespace berlebih, dan karakter non-alfanumerik (`[^a-z0-9\s]`).
3. **Normalisasi kata tidak baku**: mengubah singkatan/kata informal (seperti `yg`, `dgn`, `utk`, `krn`, `tdk`, `gak`, `ga`, `nggak`, `dlm`, `sdh`, `blm`) berdasarkan kamus normalisasi dari artefak training.
4. **Tokenisasi**: memecah teks menjadi token berdasarkan spasi.
5. **Stopword removal**: menggunakan daftar stopword **Sastrawi** sambil mempertahankan kata negasi penting (`tidak`, `bukan`, `belum`, `jangan`, `tanpa`).
6. **Stemming**: mengubah kata berimbuhan ke bentuk dasar menggunakan **Sastrawi**.

## Arsitektur LSTM

```text
Input Sequence (shape=(220,), int32)
   -> Embedding(input_dim=15000, output_dim=128, mask_zero=True)
   -> LSTM(64, dropout=0.2)
   -> Dropout(0.3)
   -> Dense(NUM_CLASSES, activation='softmax')
```

- **Optimizer**: Adam (`learning_rate=0.001`)
- **Loss**: `sparse_categorical_crossentropy`
- **Callbacks**: `EarlyStopping(patience=3, restore_best_weights=True)`, `ReduceLROnPlateau(factor=0.5, patience=2)`, `ModelCheckpoint`
- **Hasil Evaluasi Test Set (1.694 data)**:
  - **Accuracy**: `0.9008` (90.08%)
  - **Macro Precision**: `0.8818`
  - **Macro Recall**: `0.8674`
  - **Macro F1-score**: `0.8741`

## Struktur Folder

```text
Deploy/
├── app.py                  # Antarmuka web Streamlit
├── preprocessing.py        # Pipeline preprocessing teks identik notebook
├── prediction.py           # Loader artefak model & fungsi inferensi LSTM
├── requirements.txt        # Dependensi Python
├── Dockerfile              # Konfigurasi container untuk deployment (port 7860)
├── README.md               # Dokumentasi proyek
├── .gitignore              # File/folder yang diabaikan Git
├── .streamlit/
│   └── config.toml         # Konfigurasi server & tema Streamlit
├── models/
│   ├── model_lstm_berita.keras
│   ├── tokenizer_berita.json
│   ├── label_encoder_berita.joblib
│   └── config_preprocessing_berita.joblib
├── assets/
│   └── logo.png
└── tests/
    └── test_app.py         # Pengujian otomatis (pytest)
```

## Library dan Dependensi

- Python 3.12
- `tensorflow` / `tensorflow-cpu` (`2.22.0`)
- `streamlit` (`1.68.0`)
- `pandas` (`3.1.2`), `numpy` (`2.5.5`)
- `Sastrawi` (`1.0.1`)
- `joblib` (`1.6.0`), `scikit-learn` (`1.10.0`)
- `plotly` (`7.2.0`), `pillow` (`13.0.0`)

## Cara Menjalankan Aplikasi Secara Lokal

1. Pastikan Python 3.12 sudah terpasang.
2. Buat virtual environment dan instal dependensi:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```
3. Jalankan pengujian otomatis (opsional, direkomendasikan):
   ```bash
   pytest -v tests/test_app.py
   ```
4. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
5. Buka browser ke alamat lokal yang ditampilkan (umumnya `http://localhost:8501`).

## Cara Menggunakan Aplikasi

1. Buka halaman utama aplikasi.
2. Ketik atau tempel teks berita berbahasa Indonesia pada area input, atau pilih salah satu **contoh teks berita** yang tersedia.
3. Klik tombol **"Klasifikasikan Berita"**.
4. Tinjau kategori prediksi utama, persentase probabilitasnya, grafik batang, serta tabel probabilitas seluruh kategori yang diurutkan dari tertinggi ke terendah.
5. Gunakan tombol **"Hapus Input"** untuk mengosongkan formulir dan memulai pengujian teks baru.

## Cara Melakukan Deployment

### Opsi 1: Hugging Face Spaces (Direkomendasikan — Docker SDK, RAM 16 GB)

1. Buat Space baru di Hugging Face dengan SDK **Docker**.
2. Pastikan **Git LFS** aktif untuk file model `.keras`:
   ```bash
   git lfs install
   git lfs track "*.keras"
   ```
3. Push seluruh isi folder `Deploy/` (termasuk `Dockerfile`, `app.py`, `models/`, `assets/`, `requirements.txt`) ke repository Space.
4. Hugging Face Spaces akan membangun image Docker secara otomatis dan menjalankan Streamlit pada port `7860`.

### Opsi 2: Streamlit Community Cloud

1. Unggah proyek ke repository GitHub publik/privat.
2. Buka `share.streamlit.io`, pilih repository dan set main file path ke `app.py`.
3. Pastikan dependensi pada `requirements.txt` terinstal (menggunakan `tensorflow-cpu` di Linux agar lebih ringan).

## URL Aplikasi

- **URL Publik (Streamlit Community Cloud)**: https://lstm-topik-berita-indonesia-zvowhfqsse5nhdejp3juva.streamlit.app/
- **Repositori GitHub**: https://github.com/andreaszidan111/LSTM-Topik-Berita-Indonesia

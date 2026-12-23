# Character-Level Hybrid Conv1D-BiGRU for Multi-Class Malicious URL Detection

**Judul (EN):** Character-Level Hybrid Conv1D-BiGRU for Multi-Class Malicious URL Detection: Architectural Ablation and Error Analysis  
**Judul (ID):** Hibrida Conv1D-BiGRU Tingkat Karakter untuk Deteksi URL Berbahaya Multi-Kelas: Studi Ablasi Arsitektur dan Analisis Kesalahan

Repositori ini berisi kode eksperimen, konfigurasi, dan artefak penelitian untuk **UAS Deep Learning (Projek Riset Individu)**.

---

## 1. Sumber Dataset
- **Nama Dataset:** Malicious URLs Dataset (`malicious_phish.csv`)
- **Penulis / Sumber:** Manu Siddhartha (Kaggle: `sid321axn/malicious-urls-dataset`)
- **Tautan:** https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset
- **Kelas (4 Kelas):** `benign`, `defacement`, `phishing`, `malware`
- **Statistik Dataset Aktual:** `651,191` URL mentah → `641,119` URL unik setelah deduplikasi (`10,072` duplikat dihapus) → sampel terstratifikasi `60,000` URL → pembagian **42,000 Train / 9,000 Validation / 9,000 Test** (kosakata karakter `vocab_size = 257` dibangun hanya dari data latih, `max_len = 200`).
- **Batasan Etika & Data:** Seluruh eksperimen bersifat defensif (klasifikasi URL statis dari dataset publik; tidak melakukan pemindaian atau pengujian aktif terhadap sistem pihak ketiga).

---

## 2. Arsitektur Model & Desain Eksperimen
Model usulan (**Proposed Model**) dirancang menggunakan **3 trainable hidden layers** dari **3 jenis layer berbeda** (tidak menghitung `Input`, `Output`, `MaxPooling1D`, `Dropout`, maupun `Embedding`):

```
Input (200) -> Embedding (64) -> Conv1D (128, k=5, ReLU) -> MaxPooling1D (2) -> BiGRU (64x2) -> Dense (64, ReLU) -> Dropout (0.3) -> Output Dense (4, Softmax)
```

Empat eksperimen dijalankan dengan **`SEED = 42`**, data yang telah dideduplikasi, pembagian stratified **70% Train / 15% Validation / 15% Test**, *vocabulary* karakter yang dibangun hanya dari data latih, serta *balanced class weights*:

1. **Baseline:** `TF-IDF (char n-gram 3-5) + Logistic Regression`
2. **Proposed:** `Embedding -> Conv1D -> MaxPooling1D -> BiGRU -> Dense -> Dropout -> Output`
3. **Variation 1 (Ablasi Conv1D):** `Embedding -> BiGRU -> Dense -> Dropout -> Output`
4. **Variation 2 (Pure CNN):** `Embedding -> Conv1D -> MaxPooling1D -> Conv1D -> GlobalMaxPooling1D -> Dense -> Dropout -> Output`

---

## 3. Lingkungan Eksekusi & Reproduksibilitas
Eksperimen dijalankan di Google Colab dengan GPU (`results/run_metadata.json`):
- **Seed:** `42`
- **TensorFlow:** `2.22.0`
- **scikit-learn:** `1.6.1`
- **NumPy:** `2.4.6`
- **Pandas:** `2.2.3`
- **Hardware:** `/physical_device:GPU:0` (Google Colab T4 GPU)

### Cara Menjalankan Ulang (Reproduksi)
#### A. Melalui Google Colab *(Direkomendasikan)*
1. Unggah file [`notebooks/UAS_DL_Malicious_URL_Experiments.ipynb`](notebooks/UAS_DL_Malicious_URL_Experiments.ipynb) ke Google Colab.
2. Pilih runtime **GPU (T4)**: `Runtime -> Change runtime type -> T4 GPU`.
3. Pada sel ke-2, pilih `DATA_SOURCE = "kagglehub"` (otomatis mengunduh dataset) atau `"upload"` / `"drive"`.
4. Jalankan seluruh sel (`Runtime -> Run all`).
5. Di sel terakhir, unduh `uas_dl_outputs.zip` yang berisi seluruh tabel (`results/`), grafik 300 DPI (`results/figures/`), dan bobot model (`artifacts/`).

#### B. Melalui Terminal Lokal (CLI)
```bash
pip install -r requirements.txt
python -m src.train --data path/to/malicious_phish.csv --config configs/experiment_config.json --output-dir .
```

---

## 4. Ringkasan Hasil Eksperimen
Hasil evaluasi pada *test set* (`N = 9,000`) dari [`results/comparison_table.md`](results/comparison_table.md):

| Model | Macro-F1 | Macro-Precision | Macro-Recall | Accuracy | Trainable Params | Epochs | Train Time (s) | Sec/Epoch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (TF-IDF + LogReg) | 0.9235 | 0.9167 | 0.9312 | 0.9450 | 0 | 1 | 16.63 | 16.63 |
| Proposed (Conv1D + BiGRU + Dense) | 0.9400 | 0.9352 | **0.9458** | 0.9567 | 140,548 | 15 | 80.04 | 5.34 |
| Variation 1 (No Conv1D: BiGRU + Dense) | 0.8828 | 0.8689 | 0.8997 | 0.9202 | 74,884 | 15 | 72.83 | 4.86 |
| Variation 2 (Pure CNN: 2xConv1D + Dense) | **0.9434** | **0.9516** | 0.9360 | **0.9633** | 115,332 | 11 | 46.26 | 4.21 |

### Temuan Utama
- **Dampak Lapisan `Conv1D` (+5.72% Macro-F1):** Menghapus `Conv1D` pada *Variation 1* menurunkan Macro-F1 dari `0.9400` menjadi `0.8828`, membuktikan bahwa ekstraksi fitur n-gram karakter lokal oleh `Conv1D` merupakan komponen paling krusial.
- **Keunggulan `Macro-Recall` pada Model Usulan (`0.9458`):** *Proposed* (`Conv1D + BiGRU + Dense`) mencatat `Macro-Recall` tertinggi serta F1 terbaik untuk kelas `defacement` (`0.9866`) dan `malware` (`0.9376`), dengan hanya `95` URL *phishing* yang lolos sebagai *benign* (dibanding `146` pada *Pure CNN*).
- **Trade-off Efisiensi pada `Pure CNN`:** *Variation 2* (`2xConv1D + Dense`) mencapai Macro-F1 tertinggi (`0.9434`) dan waktu latih lebih cepat (`46.26 s`, 11 epoch dengan *EarlyStopping* terbaik di epoch ke-8), menjadikannya alternatif efisien saat presisi dan latensi diprioritaskan.

---

## 5. Struktur Direktori
```
uas-dl-malicious-url/
├── configs/
│   └── experiment_config.json
├── notebooks/
│   └── UAS_DL_Malicious_URL_Experiments.ipynb
├── paper/
│   └── IJAIN_Draft_Manuscript.md
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── models.py
│   ├── evaluate.py
│   └── train.py
├── results/
│   ├── figures/
│   ├── architecture_tables.md
│   ├── comparison_table.csv
│   ├── comparison_table.md
│   ├── error_analysis_proposed.csv
│   ├── proposed_architecture.csv
│   └── run_metadata.json
├── artifacts/
│   ├── char_vocab.json
│   ├── label_mapping.json
│   └── proposed_conv1d_bigru.keras
├── CONTINUATION_NOTES.md
├── LICENSE
├── README.md
└── requirements.txt
```

---

## 6. Lisensi & Sitasi
- **Lisensi Kode:** [MIT License](LICENSE)
- **Zenodo DOI:** `[TBD — isi dengan DOI Zenodo setelah record diterbitkan]`
- **Release:** `v1.0-uas`

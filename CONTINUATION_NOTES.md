# Catatan Lanjutan Penelitian (Soal 3.3)

Dokumen ini merangkum hal yang berhasil, hal yang gagal/tantangan, keterbatasan penelitian, serta 3 ide pengembangan lanjutan yang layak diangkat menjadi topik skripsi berdasarkan hasil eksperimen aktual (`SEED = 42`, TensorFlow `2.22.0`, Google Colab GPU T4).

---

## 1. Hal yang Berhasil
- **Reproduksibilitas Penuh (`SEED = 42`):** Keempat eksperimen (*Baseline*, *Proposed*, *Variation 1*, dan *Variation 2*) berhasil dijalankan secara deterministik pada sampel terstratifikasi `60,000` URL unik (dari `641,119` URL hasil deduplikasi) dengan pembagian `42,000 / 9,000 / 9,000` dan kosakata karakter latih (`vocab_size = 257`).
- **Pembuktian Peran Krusial `Conv1D` (+5.72% Macro-F1):** Penambahan blok `Conv1D (128, k=5) + MaxPooling1D(2)` pada model usulan meningkatkan `Macro-F1` dari `0.8828` (*Variation 1: No Conv1D*) menjadi `0.9400` (*Proposed*), membuktikan bahwa ekstraksi pola n-gram karakter lokal sangat penting sebelum pemodelan urutan `BiGRU`.
- **Recall Tertinggi pada Model Usulan:** Model *Proposed* (`Conv1D + BiGRU + Dense`) mencapai `Macro-Recall` tertinggi (`0.9458`) serta skor F1 tertinggi untuk kelas `defacement` (`0.9866`) dan `malware` (`0.9376`), dengan hanya `95` URL *phishing* yang salah diprediksi sebagai *benign* (lebih sedikit dibandingkan `146` pada *Pure CNN* dan `129` pada *Baseline*).
- **Efisiensi Komputasi pada Variasi Pure CNN:** *Variation 2* (`2xConv1D + GlobalMaxPooling1D + Dense`) mencapai `Macro-F1` tertinggi (`0.9434`) dengan parameter lebih sedikit (`115,332` vs `140,548`) dan waktu latih `46.26 s` (`4.21 s/epoch`, berhenti lebih awal di epoch 11 dengan bobot terbaik pada epoch 8).

## 2. Hal yang Gagal / Tantangan yang Ditemukan
- **Konfusi Tinggi pada Pasangan `benign <-> phishing`:** Pada seluruh model, kesalahan terbanyak terjadi antara kelas `benign` dan `phishing` (pada model *Proposed*: `221` URL *benign* diprediksi sebagai *phishing*, dan `95` URL *phishing* lolos sebagai *benign*).
- **Underfitting / Konvergensi Lambat pada *Variation 1* (`No Conv1D`):** Tanpa *layer* `Conv1D` dan *pooling*, `BiGRU` harus memproses sekuens penuh `200` karakter secara langsung sehingga *validation loss* tertahan di sekitar `~0.24` hingga epoch ke-15 (`Macro-F1 = 0.8828`, tertinggal dari *Baseline* `0.9235`).
- **Overfitting Lebih Dini pada *Variation 2* (`Pure CNN`):** Meski unggul secara kecepatan dan `Macro-F1`, *Pure CNN* mulai mengalami lonjakan *validation loss* setelah epoch ke-8 (naik ke `~0.166` di epoch ke-9), sementara *Proposed* masih membaik hingga epoch ke-14.
- **Derau Label (*Label Noise*) pada Dataset Publik:** Analisis kesalahan (`results/error_analysis_proposed.csv`) menemukan entri seperti `https://netdna.bootstrapcdn.com/font-awesome/4.1.0/css/font-awesome.css` yang berlabel `malware` pada dataset asli, serta URL sangat pendek (misal `tomas.datanom.fi`) atau alamat IP mentah (`http://200.129.154.179`) yang memicu kesalahan prediksi berkeyakinan tinggi (`>0.999`).

---

## 3. Keterbatasan Penelitian
1. **Ketergantungan pada Snapshot Dataset Statis:** Model dilatih dan dievaluasi pada satu *snapshot* dataset publik (`malicious_phish.csv` dengan sampel terstratifikasi `60,000` dari `641,119` URL unik), sehingga belum diuji terhadap pergeseran distribusi (*domain shift*) dari URL berbahaya terbaru dan masih mewarisi potensi *label noise* dari *threat feed* asal.
2. **Representasi Berbasis Karakter Murni (Lexical-Only):** Model hanya membaca string URL (maksimal `200` karakter pertama) tanpa memanfaatkan sinyal eksternal seperti usia domain (*WHOIS*), catatan DNS, sertifikat SSL/TLS, maupun konten HTML halaman tujuan. Akibatnya, halaman sah yang disusupi (*compromised legitimate URL* seperti `nubyonrails.com/...`) atau kata kunci merek perbankan pada URL sah (`www.thewildeys.com/chase/`) sulit dibedakan hanya dari teks URL-nya.
3. **Evaluasi Menggunakan Satu Seed Tunggal:** Seluruh eksperimen dijalankan dengan satu nilai seed tetap (`SEED = 42`); pengulangan multi-seed (misalnya 3–5 seed) diperlukan untuk mengukur simpangan baku (*standard deviation*) dan signifikansi statistik secara lebih ketat.
4. **Potensi Pemotongan URL Panjang:** Batas panjang sekuens `max_len = 200` dapat memotong bagian *query string* pada URL yang sangat panjang, meskipun mayoritas informasi domain dan *path* utama berada di 200 karakter awal.

---

## 4. Tiga Ide Pengembangan untuk Skripsi
1. **Uji Ketahanan Adversarial (*Adversarial Robustness*) terhadap Obfuskasi & Homoglyph URL:**
   - Menguji seberapa rentan model `Conv1D-BiGRU` dan `Pure CNN` terhadap serangan manipulasi karakter seperti *typosquatting*, substitusi *homoglyph* Unicode/punycode, dan penambahan *benign padding* pada *query parameter*, lalu menerapkan *adversarial training* untuk meningkatkan ketahanan model.
2. **Kompresi Model (*Knowledge Distillation* & Kuantisasi) untuk Deteksi Real-Time di Ekstensi Browser:**
   - Melakukan *knowledge distillation* dari model hibrida (`Conv1D-BiGRU`) atau model *transformer* URL ke arsitektur `Pure CNN` ringan yang dikuantisasi ke format **ONNX / TensorFlow Lite / TensorFlow.js**, sehingga dapat berjalan langsung di sisi klien (*browser extension*) dengan latensi milidetik tanpa mengirim riwayat browsing pengguna ke server eksternal.
3. **Explainable AI (XAI) Tingkat Karakter untuk Audit Analis Keamanan:**
   - Mengintegrasikan metode atribusi seperti **Integrated Gradients** atau **1D Grad-CAM** di atas layer `Embedding` / `Conv1D` untuk menyorot segmen karakter spesifik pada URL (misal token merek perbankan atau jalur direktori tersembunyi) yang mendorong keputusan klasifikasi, guna membantu analis SOC (*Security Operations Center*) memverifikasi peringatan secara cepat dan menyaring *false positive*.

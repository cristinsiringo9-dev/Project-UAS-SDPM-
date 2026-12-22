# Prediksi Churn 90 Hari pada Toko Online — UAS Sains Data & Pembelajaran Mesin

[![Buka di Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<USERNAME>/<NAMA-REPO>/blob/main/standalone/UAS_SDPM_Colab.ipynb)

Proyek UAS **21S4104 Sains Data dan Pembelajaran Mesin** (S-1 Manajemen Rekayasa), jalur **Digital/Jasa**.
Penulis: **[NAMA]** · NIM **[NIM]** · Kelas **[KELAS]** · TA 2026/2027 · Dosen: **[NAMA DOSEN]**

## Ringkasan
Toko online ingin tahu **pelanggan aktif mana yang tidak akan membeli lagi dalam 90 hari** (churn) agar kampanye retensi tidak boros. Proyek ini membersihkan data transaksi publik, merancang evaluasi temporal bebas *data leakage*, membandingkan **Logistic Regression, ANN/MLP, LSTM, dan GRU**, menjalankan **15 eksperimen** terdokumentasi, dan menerjemahkan hasilnya menjadi tiga keputusan bisnis beserta analisis risiko dan keamanan.

## Hasil utama
| Model | Parameter | ROC-AUC uji | PR-AUC uji |
|---|---|---|---|
| Logistic Regression (C=0,001) | 12 | 0,7539 | 0,672 |
| ANN/MLP | 929 | 0,7543 ± 0,005 | 0,669 |
| LSTM | 1.873 | 0,7544 ± 0,009 | 0,670 |
| GRU | 1.569 | 0,7548 ± 0,009 | 0,672 |

- **Keempat model setara** (selisih lebih kecil dari simpangan baku antar-seed); urutan bulanan tidak menambah informasi di atas fitur agregat. Dipilih Logistic Regression: sederhana, cepat, dapat dijelaskan.
- Dalam **simulasi berbasis asumsi** (bukan dampak terukur), memilih pelanggan hanya dari probabilitas churn kalah dari memilih acak; memeringkat dengan *nilai terancam* (probabilitas × nilai belanja) jauh lebih baik.
- Model lebih lemah pada pelanggan bernilai rendah (ROC-AUC 0,60 vs 0,77) sehingga akun besar memerlukan tinjauan manusia.

## Cara menjalankan
**Dataset tidak disertakan.** Unduh `online_retail_II.xlsx` dari https://archive.ics.uci.edu/dataset/502/online+retail+ii.

### A. Paling mudah: versi mandiri di Google Colab
1. Klik badge **Buka di Colab** di atas (atau unggah `standalone/UAS_SDPM_Colab.ipynb` ke Colab).
2. **Runtime → Run all**; saat muncul tombol **Choose Files**, pilih `online_retail_II.xlsx`.
3. Eksekusi pertama ±8–10 menit (membaca Excel, melatih model, 14 eksperimen). Tidak membutuhkan folder lain. Detail: [`standalone/README.md`](standalone/README.md).

### B. Lokal dengan struktur repo lengkap
```bash
git clone https://github.com/<USERNAME>/<NAMA-REPO>.git && cd <NAMA-REPO>
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# letakkan online_retail_II.xlsx di folder data/
python uas_sdpm_main.py --data data/online_retail_II.xlsx            # alur inti lengkap, 3 seed
python uas_sdpm_main.py --data data/online_retail_II.xlsx --seeds 1  # versi cepat
python scripts/build_dataset.py && python scripts/run_group.py E8    # satu eksperimen dari terminal
jupyter notebook notebooks/                                           # 01_eda_preprocessing, uas_sdpm
```
Keluaran `uas_sdpm_main.py` memuat kolom `selisih_vs_laporan` untuk membandingkan dengan angka laporan (LogReg harus ≈ 0; model Keras wajar ≤ 0,005 karena versi/perangkat).

## Struktur folder
```
├── README.md · LICENSE · requirements.txt · requirements-freeze.txt · .gitignore
├── uas_sdpm_main.py        # skrip utama: seluruh alur inti (butuh src/)
├── standalone/             # VERSI MANDIRI tanpa src/: UAS_SDPM_Colab.ipynb + uas_sdpm_standalone.py
├── src/                    # modul inti: preprocessing, features, models, training, evaluation, experiments, final, business, manual_nn
├── scripts/                # build_dataset, run_group, make_outputs, make_experiment_log, make_dashboard, predict_example, build_notebook
├── notebooks/              # 01_eda_preprocessing.ipynb, uas_sdpm.ipynb (versi repo)
├── config/config.json      # konfigurasi mesin-terbaca (split, fitur, hiperparameter, threshold, asumsi)
├── models/                 # mlp_churn.keras, lstm_churn.keras, scaler_logreg.joblib, checksums.sha256
├── experiments/            # experiment_log.csv (15 eksperimen)
├── outputs/                # figures/, metrics/, cache/ (hasil eksperimen untuk eksekusi cepat)
├── dashboard/              # dashboard_uas_sdpm.xlsx
├── presentation/           # slide_uas_sdpm.pptx
├── report/                 # laporan_uas_sdpm.docx / .pdf
├── docs/                   # dokumentasi teknis, model card, peta kode, referensi
└── data/                   # (kosong) letakkan dataset di sini; tidak di-commit
```

## Data
- **Sumber:** Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D — transaksi toko online Inggris, 1 Des 2009 – 9 Des 2011. Lisensi **CC BY 4.0** menurut halaman UCI (mirror lain dapat berbeda).
- **Pembersihan:** 1.067.371 baris → 776.577 baris penjualan valid dari 5.852 pelanggan (dedup sheet yang tumpang tindih, buang baris tanpa Customer ID, kode non-produk, harga ≤ 0). Log: `outputs/metrics/cleaning_log.csv`.
- **Desain:** unit analisis pelanggan pada cutoff akhir bulan; riwayat 6 bulan; target churn = tidak ada pembelian 90 hari sesudah cutoff; split temporal dengan *purging* (train Mei–Nov 2010, validasi Feb–Mar 2011, uji Jun–Agu 2011); scaler dipelajari dari train saja.
- **Privasi:** Customer ID anonim, tetapi tetap data perilaku. Jangan meng-commit dataset atau berkas hasil skoring pelanggan.

## Dokumentasi
| Dokumen | Isi |
|---|---|
| [`report/laporan_uas_sdpm.pdf`](report/laporan_uas_sdpm.pdf) | Laporan lengkap (konteks, data, rumus, model, 15 eksperimen, evaluasi, keputusan bisnis, tren, keamanan, keterbatasan) |
| [`docs/DOKUMENTASI_TEKNIS_DAN_ARTEFAK_MODEL.pdf`](docs/DOKUMENTASI_TEKNIS_DAN_ARTEFAK_MODEL.pdf) | Lingkungan, konfigurasi, artefak, reproduksi, pemantauan, keamanan |
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | Penggunaan, batasan, kinerja per kelompok |
| [`docs/PETA_KODE.md`](docs/PETA_KODE.md) | Menelusuri angka laporan ke kode |
| [`docs/REFERENSI.md`](docs/REFERENSI.md) | Daftar referensi |
| [`experiments/experiment_log.csv`](experiments/experiment_log.csv) | Pertanyaan, perubahan, hasil, dan interpretasi tiap eksperimen |

## Keamanan dan etika
Tidak ada kredensial di repo. Verifikasi checksum sebelum memuat model (`cd models && sha256sum -c checksums.sha256`); muat berkas `.joblib`/`.keras` hanya dari sumber tepercaya. Model bukan untuk keputusan otomatis bernilai besar tanpa tinjauan manusia dan tidak membuktikan sebab-akibat.

## Keterbatasan
Satu peritel UK dan dua tahun data (satu siklus musiman); baris tanpa Customer ID dibuang; prevalensi churn bergeser antar periode; model sekuensial tidak mengungguli baseline; **nilai uang adalah simulasi berbasis asumsi** (uplift 15%, £3 per kontak, margin 30%) dan perlu uji A/B; penjelasan fitur tidak stabil pada fitur berkorelasi.

## Penggunaan AI
[Isi sesuai kebijakan mata kuliah: jelaskan bagian yang dibantu AI (mis. kerangka kode dan dokumen) dan bagian yang dikerjakan, dijalankan ulang, dan diverifikasi sendiri.]

## Lisensi
Kode dan dokumen: MIT (lihat [`LICENSE`](LICENSE)). Dataset: milik UCI (CC BY 4.0 menurut halaman UCI), tidak disertakan; wajib atribusi.

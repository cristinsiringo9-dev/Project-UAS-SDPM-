Proyek UAS Sains Data dan Pembelajaran Mesin (21S4104) · Prediksi churn
90 hari pada pelanggan toko online · Cristin R. Siringoringo · 21S23060

# 1. Judul proyek

1.  Prediksi Churn 90 Hari pada Toko Online (Online Retail II)

# 2. Entri bagian "Proyek" (Projects)

<table>
<colgroup>
<col style="width: 22%" />
<col style="width: 77%" />
</colgroup>
<thead>
<tr class="header">
<th><strong>Kolom LinkedIn</strong></th>
<th><strong>Isi</strong></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>Nama proyek</td>
<td>Prediksi Churn 90 Hari pada Toko Online (Online Retail II)</td>
</tr>
<tr class="even">
<td>Tanggal</td>
<td>Desember 2026</td>
</tr>
<tr class="odd">
<td>Terkait dengan</td>
<td>Institut Teknologi Del · S-1 Manajemen Rekayasa · mata kuliah Sains
Data dan Pembelajaran Mesin</td>
</tr>
<tr class="even">
<td>Tautan</td>
<td>GitHub:
https://github.com/cristinsiringo9-dev/Project-UAS-SDPM-<br />
Notebook Colab:
https://colab.research.google.com/drive/1E4SELeyR2W12FPk_0hac-pfn4kK5vKEt?usp=sharing<br />
Video: https://youtu.be/vgbfMb__nNA</td>
</tr>
<tr class="odd">
<td>Keahlian yang ditandai</td>
<td>Python · scikit-learn · TensorFlow/Keras · Pandas · NumPy · Machine
Learning · Deep Learning · Customer Churn Prediction · Data Cleaning ·
Pencegahan Data Leakage · Evaluasi Model · Responsible AI · Visualisasi
Data</td>
</tr>
<tr class="even">
<td>Media yang disarankan</td>
<td>Slide presentasi (21S23060_CristinSiringoringo_SlidePresentasi.pptx,
diunggah sebagai PDF); tidak memuat data pribadi</td>
</tr>
</tbody>
</table>

**Deskripsi:**

> Proyek UAS Sains Data dan Pembelajaran Mesin yang memprediksi
> pelanggan aktif toko online yang tidak membeli lagi dalam 90 hari
> (churn), memakai dataset publik Online Retail II (UCI, CC BY 4.0).
>
> Saya membersihkan 1,07 juta baris transaksi menjadi 776.577 baris
> valid, merancang split temporal dengan purging untuk mencegah data
> leakage, lalu membandingkan Logistic Regression, MLP, LSTM, dan GRU
> (Keras/TensorFlow) melalui 15 eksperimen terdokumentasi.
>
> Hasil: keempat model setara (ROC-AUC uji sekitar 0,754); Logistic
> Regression dipilih karena sederhana dan dapat dijelaskan. Dalam
> simulasi berbasis asumsi, memeringkat pelanggan dengan "nilai
> terancam" (probabilitas churn × nilai belanja) jauh lebih baik
> daripada probabilitas churn saja. Kode, notebook, dan slide tersedia
> di GitHub.

# 3. Draf postingan feed

> Model yang lebih rumit ternyata tidak selalu lebih baik. Itu pelajaran
> terbesar dari proyek UAS Sains Data dan Pembelajaran Mesin saya.
>
> Saya memprediksi churn 90 hari pada toko online (dataset publik Online
> Retail II dari UCI): 1,07 juta baris transaksi menjadi 776.577 baris
> valid dari 5.852 pelanggan.
>
> Yang saya kerjakan:
>
> • Membersihkan data (menemukan dua sheet yang tumpang tindih dan baris
> tanpa ID pelanggan)
>
> • Membuat split temporal dengan purging agar tidak ada data leakage
>
> • Membandingkan Logistic Regression, MLP, LSTM, dan GRU lewat 15
> eksperimen terdokumentasi
>
> • Membuktikan perhitungan neuron dan gradien dengan NumPy yang cocok
> dengan Keras
>
> Temuan:
>
> → Keempat model setara (ROC-AUC uji sekitar 0,754; selisihnya lebih
> kecil dari variasi antar-seed). Urutan bulanan tidak menambah
> informasi di atas fitur agregat.
>
> → Dalam simulasi berbasis asumsi, memilih pelanggan hanya dari
> probabilitas churn tertinggi justru kalah dari memilih acak, karena
> pelanggan paling berisiko umumnya berbelanja kecil. Memeringkat dengan
> probabilitas × nilai belanja jauh lebih baik.
>
> → Model lebih lemah pada pelanggan bernilai rendah (AUC 0,60 vs 0,77),
> jadi akun besar tetap perlu tinjauan manusia.
>
> Catatan: angka uang adalah simulasi dengan asumsi dan belum diuji A/B.
>
> Kode, notebook, dan slide:
> https://github.com/cristinsiringo9-dev/Project-UAS-SDPM-
>
> \#DataScience \#MachineLearning \#DeepLearning \#CustomerChurn
> \#ResponsibleAI

# 4. Tabel bukti: klaim, angka, dan lokasi

Lokasi mengacu ke notebook (21S23060_Cristin R.
Siringoringo_NotebookUAS.ipynb) di repository GitHub.

| **No** | **Klaim di draf**                                                | **Bukti (angka)**                                                                                                               | **Lokasi**                                              |
|--------|------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------|
| 1      | 1,07 juta baris menjadi 776.577 baris valid dari 5.852 pelanggan | 1.067.371 → 776.577 baris; 5.852 pelanggan                                                                                      | Bagian 2, Pembersihan data                              |
| 2      | Dua sheet tumpang tindih                                         | 22.523 baris ganda (1.067.371 → 1.044.848)                                                                                      | Bagian 2, Pembersihan data                              |
| 3      | Split temporal dengan purging                                    | Train s/d cutoff 30 Nov 2010 (label selesai 28 Feb 2011); val 28 Feb–31 Mar 2011 (label selesai 29 Jun); uji 30 Jun–31 Agu 2011 | Bagian 3, Fitur, label, dan split temporal              |
| 4      | Empat model setara, ROC-AUC uji sekitar 0,754                    | LogReg 0,7539; MLP 0,7543; LSTM 0,7544; GRU 0,7548; sd antar-seed 0,005–0,009                                                   | Bagian 9, Evaluasi akhir                                |
| 5      | 15 eksperimen terdokumentasi                                     | 15 baris (E1–E15) dengan pertanyaan, perubahan, hasil, interpretasi                                                             | Bagian 8, Eksperimen dinamis (E1–E15); E12 di Bagian 9b |
| 6      | Neuron/gradien NumPy cocok dengan Keras                          | Selisih maksimum forward pass 6×10⁻⁸; gradien bobot selisih 0                                                                   | Bagian 4 (neuron NumPy) dan eksperimen E15              |
| 7      | Memilih berdasarkan P(churn) saja kalah dari acak (simulasi)     | Nilai bersih simulasi £2.178 vs acak £5.289                                                                                     | Bagian 10, simulasi kebijakan retensi (SIMULASI)        |
| 8      | Nilai terancam jauh lebih baik                                   | £21.409 dengan 30% kontak (biaya £7.479) vs hubungi semua £22.890 (biaya £24.939)                                               | Bagian 10, simulasi kebijakan retensi (SIMULASI)        |
| 9      | Model lebih lemah pada pelanggan bernilai rendah                 | ROC-AUC 0,597 (rendah) vs 0,771 (tinggi); recall 33% pada nilai tinggi                                                          | Bagian 9b, audit per kelompok                           |
| 10     | Dataset publik berlisensi CC BY 4.0                              | Online Retail II, UCI, doi 10.24432/C5CG6D; lisensi menurut halaman UCI                                                         | README.md, bagian Data                                  |

# 5. Pernyataan penggunaan AI

Asisten AI digunakan untuk membantu menyusun kerangka kode, dokumen, dan
draf portofolio ini.

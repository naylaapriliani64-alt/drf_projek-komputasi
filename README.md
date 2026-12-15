# Pengaruh Disorder Acak terhadap Lokalisasi Gelombang pada Kisi Kuasiperiodik 1D (⁷Li)

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-array-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-eigh__tridiagonal-8CAAE6?logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-plot-11557c)

Repositori ini berisi kode simulasi, hasil, dan laporan jurnal proyek **Fisika Komputasi** tentang bagaimana
**disorder acak** memengaruhi **lokalisasi gelombang** pada kisi kuasiperiodik 1D (model **Aubry–André**).
Sistem dimodelkan sebagai satu atom litium-7 tanpa interaksi pada kisi optik bikromatik. Tingkat lokalisasi
diukur dengan **inverse participation ratio (IPR)**.

## Daftar Isi
- [Latar Belakang & Tujuan](#latar-belakang--tujuan)
- [Metodologi](#metodologi)
- [Struktur Direktori](#struktur-direktori)
- [Cara Menjalankan](#cara-menjalankan)
- [Hasil](#hasil)
- [Batas Keberlakuan](#batas-keberlakuan)
- [Tim Penulis](#tim-penulis)
- [Rujukan](#rujukan)

## Latar Belakang & Tujuan
Pada kisi kuasiperiodik, fungsi gelombang dapat berubah dari menyebar menjadi terlokalisasi bergantung pada
potensial yang bekerja. Penelitian ini menanyakan: **seberapa kuat disorder acak yang ditambahkan ke potensial
kuasiperiodik meningkatkan lokalisasi?** Tujuannya mengukur perubahan ⟨IPR⟩ terhadap kekuatan disorder *W*
dan memperlihatkan perubahan bentuk fungsi gelombang keadaan dasar.

## Metodologi
Hamiltonian tight-binding (rujukan: Modugno, 2009):

```
H = -t0 Σ (|i><i+1| + h.c.) + Σ V_i |i><i|
V_i = V0 cos(2π β i + φ) + ε_i ,   ε_i ~ U(-W/2, W/2),   β = (√5 - 1)/2
```

| Parameter | Nilai |
|-----------|-------|
| Ukuran sistem N | 200 situs |
| Hopping t₀ | 1 (satuan energi) |
| Amplitudo kuasiperiodik V₀ | 0,5 t₀ (fase menyebar, di bawah ambang V₀ = 2t₀) |
| Disorder W | 0–5 t₀ (26 nilai) |
| Sampel disorder M | 20 per nilai W |
| λ₁ (kisi utama) | 1064 nm |
| Kedalaman kisi | s = 10 E_R (asumsi) |

Langkah komputasi: bangun Hamiltonian tridiagonal → diagonalisasi dengan `scipy.linalg.eigh_tridiagonal`
→ hitung IPR tiap keadaan eigen → rata-rata terhadap semua keadaan dan 20 realisasi disorder
(galat baku σ/√M). Ketepatan solver diperiksa terhadap `numpy.linalg.eigh` dan `eigsh`.

Skrip yang sama juga memuat analisis kinerja (waktu & memori), akurasi (solusi analitik rantai bebas,
eksponen Lyapunov, konvergensi terhadap N dan M), serta uji aspek fisis.

## Struktur Direktori
```
lokalisasi-li7/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   └── simulasi_lokalisasi_li7_lengkap.py   # simulasi + analisis (satu file)
├── results/
│   ├── hasil_li7.png          # Gambar 1: <IPR> vs W dan keadaan dasar
│   ├── gambar2_kinerja.png    # Gambar 2: waktu, memori, bottleneck
│   ├── gambar3_akurasi.png    # Gambar 3: konvergensi N, M, validasi Lyapunov
│   ├── gambar4_fisis.png      # Gambar 4: aspek fisis
│   └── output_terminal.txt    # keluaran lengkap program
└── docs/
    └── Jurnal_Komputasi_Kelompok7_Revisi.docx
```

## Cara Menjalankan
```bash
# 1. Salin repositori
git clone https://github.com/<username>/lokalisasi-li7.git
cd lokalisasi-li7

# 2. (opsional) buat virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux

# 3. Pasang pustaka
pip install -r requirements.txt

# 4. Jalankan dari folder utama repositori
python src/simulasi_lokalisasi_li7_lengkap.py --simulasi   # hanya Gambar 1 (~30 detik)
python src/simulasi_lokalisasi_li7_lengkap.py --cepat      # Gambar 1-4 tanpa N = 3000, 4000 (~1,5 menit)
python src/simulasi_lokalisasi_li7_lengkap.py              # lengkap (~3 menit)
```
Tambahkan `--tanpa-layar` bila hanya ingin menyimpan gambar tanpa membuka jendela grafik.
Gambar tersimpan di folder `results/`.

## Hasil
![Gambar 1](results/hasil_li7.png)

| W/t₀ | ⟨IPR⟩ | Keterangan |
|------|-------|-----------|
| 0 | 0,0098 | menyebar (efek ukuran hingga, ∝ 1/N) |
| 2 | 0,126 | mulai terlokalisasi |
| 5 | 0,317 | sekitar 32 kali lebih terlokalisasi daripada W = 0 |

- Kenaikan ⟨IPR⟩ berlangsung **bertahap**, tanpa lonjakan pada satu nilai *W* tertentu, sesuai penskalaan Anderson 1D.
- Keadaan dasar pada W = 2 dan 5 menurun eksponensial beberapa orde besar dari pusat lokalisasi.
- Solver tridiagonal setara akurasinya dengan diagonalisasi penuh (residu ~10⁻¹⁵) dan jauh lebih cepat untuk N besar.

Gambar dan angka lain: lihat folder `results/` dan [jurnal](docs/Jurnal_Komputasi_Kelompok7_Revisi.docx).

## Batas Keberlakuan
- Model satu atom tanpa interaksi (tanpa efek many-body atau interaksi atom).
- Kedalaman kisi s = 10 E_R adalah asumsi; konversi ke satuan Hz bergantung pada nilai ini.
- N = 200 menimbulkan efek ukuran hingga, terutama pada W kecil.
- M = 20 cukup untuk melihat tren, tetapi belum untuk presisi di bawah 1%.
- Hasil waktu komputasi bergantung pada perangkat keras.

## Tim Penulis
Kelompok 7, Program Studi Fisika, Universitas Pendidikan Indonesia:
Adzhani Puspita Pratami, Hanifah Durrotul Laili, Muhamad Umar Ma'ruf, Nayla Apriliani.

## Rujukan
Modugno, M. (2009). Exponential localization in one-dimensional quasi-periodic optical lattices.
*New Journal of Physics*. Daftar pustaka lengkap ada di [jurnal](docs/Jurnal_Komputasi_Kelompok7_Revisi.docx).

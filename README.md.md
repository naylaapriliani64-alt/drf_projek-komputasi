# Analisis Pengaruh Disorder Acak terhadap Lokalisasi Gelombang pada Kisi Kuasiperiodik Satu Dimensi

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-array-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-eigh__tridiagonal-8CAAE6?logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-plot-11557c)

Repositori ini berisi kode simulasi, hasil, dan laporan jurnal dari proyek **Fisika Komputasi** tentang bagaimana **disorder acak** memengaruhi **lokalisasi gelombang** pada kisi kuasiperiodik 1D (model **Aubry–André**). Sistem dimodelkan sebagai satu atom litium-7 tanpa interaksi pada kisi optik bikromatik. Tingkat lokalisasi diukur dengan *inverse participation ratio* (IPR).

## Daftar Isi

- [Latar Belakang & Tujuan](#latar-belakang--tujuan)
- [Metodologi](#metodologi)
- [Struktur Direktori](#struktur-direktori)
- [Cara Menjalankan](#cara-menjalankan)
- [Hasil](#hasil)
- [Batas Keberlakuan](#batas-keberlakuan)
- [Tim](#tim)

## Latar Belakang & Tujuan

Disorder dapat mengubah keadaan gelombang dari *extended* (menyebar) menjadi *localized* (terkonsentrasi), yang dikenal sebagai lokalisasi Anderson. Model Aubry–André adalah model standar kisi kuasiperiodik, dengan transisi lokalisasi pada $V_0/t_0 = 2$ tanpa disorder. Proyek ini menggabungkan potensial kuasiperiodik **dan** disorder acak dalam satu Hamiltonian, lalu memvariasikan kekuatan disorder $W$ sebagai parameter kendali.

Tujuan:

1. Menganalisis pengaruh kekuatan disorder acak $W$ terhadap tingkat lokalisasi (rata-rata IPR).
2. Mengamati perubahan distribusi fungsi gelombang keadaan dasar pada beberapa nilai $W$.
3. Menentukan apakah peningkatan lokalisasi berlangsung bertahap atau mendadak.
4. Memvalidasi ketelitian dan efisiensi solver tridiagonal dibandingkan diagonalisasi matriks penuh dan metode iteratif `eigsh`.

## Metodologi

**Potensial total** pada situs ke-$i$:

$$V_i = V_0 \cos(2\pi\beta i + \phi) + \epsilon_i, \qquad \epsilon_i \sim U\left(-\tfrac{W}{2}, \tfrac{W}{2}\right)$$

**Hamiltonian *tight-binding***:

$$H = -t_0 \sum_i \left(|i\rangle\langle i+1| + |i+1\rangle\langle i|\right) + \sum_i V_i |i\rangle\langle i|$$

Matriksnya tridiagonal (diagonal $V_i$, luar-diagonal $-t_0$), sehingga diselesaikan dengan `scipy.linalg.eigh_tridiagonal`.

**IPR** tiap keadaan eigen dan rata-ratanya terhadap seluruh keadaan eigen dan $M$ sampel disorder:

$$\mathrm{IPR}_n = \sum_{i=1}^{N} |\psi_n(i)|^4, \qquad \langle \mathrm{IPR} \rangle = \frac{1}{M}\sum_{m=1}^{M}\left[\frac{1}{N}\sum_{n=1}^{N}\mathrm{IPR}_{n,m}\right]$$

IPR ≈ $1/N$ berarti fungsi gelombang menyebar; IPR → 1 berarti terpusat di satu situs.

**Alur program** (`src/lokalisasi_disorder.py`):

1. Hitung parameter fisis ⁷Li ($E_R$, $t_0$) dari kedalaman kisi $s = 10\,E_R$.
2. Untuk tiap $W$ (26 nilai, 0–5 $t_0$), bangkitkan 20 realisasi disorder (seed `12345`).
3. Susun Hamiltonian tridiagonal, hitung nilai/fungsi eigen, lalu IPR.
4. Rata-ratakan dan hitung galat baku $\sigma/\sqrt{M}$ (`ddof=1`).
5. Buat grafik IPR vs $W$ dan rapat probabilitas keadaan dasar untuk $W = 0, 2, 5$.
6. Bandingkan solver: `numpy.linalg.eigh` (dense), `eigh_tridiagonal`, dan `eigsh`.

**Parameter simulasi**

| Parameter | Simbol | Nilai |
| --- | --- | --- |
| Jumlah titik kisi | $N$ | 200 |
| Energi *hopping* (satuan energi) | $t_0$ | 1 (≈ 482 Hz × $h$) |
| Amplitudo potensial kuasiperiodik | $V_0$ | 0,5 $t_0$ |
| Parameter kuasiperiodisitas | $\beta$ | $(\sqrt{5}-1)/2$ |
| Fase | $\phi$ | 0 |
| Kekuatan disorder | $W$ | 0 s.d. 5 $t_0$ (26 nilai) |
| Sampel disorder per $W$ | $M$ | 20 |
| Panjang gelombang kisi utama / kedua | $\lambda_1/\lambda_2$ | 1064 nm / 1722 nm |
| Kedalaman kisi utama | $s$ | 10 $E_R$ |

## Struktur Direktori

```
.
├── src/
│   └── lokalisasi_disorder.py      # simulasi IPR vs W + perbandingan solver
├── results/
│   ├── hasil_li7.png               # Gambar: IPR vs W dan rapat probabilitas
│   └── output_terminal.txt         # keluaran lengkap program
├── docs/
│   └── Jurnal_Komputasi_Kelompok4_Template.docx   # laporan jurnal
├── requirements.txt
├── .gitignore
└── README.md
```

## Cara Menjalankan

```bash
git clone https://github.com/USERNAME/NAMA-REPO.git
cd NAMA-REPO
pip install -r requirements.txt
python src/lokalisasi_disorder.py
```

Program mencetak parameter ⁷Li, tabel ⟨IPR⟩ untuk seluruh $W$, dan perbandingan solver. Grafik disimpan ke `results/hasil_li7.png`. Hasil dapat direproduksi karena seed acak tetap (`SEED = 12345`).

## Hasil

### 1. Lokalisasi meningkat bertahap seiring disorder

![Hasil simulasi](results/hasil_li7.png)

| $W/t_0$ | $W/h$ (Hz) | ⟨IPR⟩ | Galat baku |
| --- | --- | --- | --- |
| 0,0 | 0 | 0,0098 | 0,0000 |
| 1,0 | 482 | 0,0605 | 0,0009 |
| 2,0 | 964 | 0,1260 | 0,0014 |
| 3,0 | 1446 | 0,1986 | 0,0024 |
| 4,0 | 1928 | 0,2595 | 0,0032 |
| 5,0 | 2410 | 0,3167 | 0,0041 |

- Tanpa disorder, ⟨IPR⟩ ≈ 0,010, sedikit di atas batas menyebar $1/N = 0{,}005$. Ini sesuai karena $V_0 = 0{,}5\,t_0$ berada di bawah nilai kritis Aubry–André ($V_0/t_0 = 2$).
- Pada $W = 5\,t_0$, ⟨IPR⟩ ≈ 0,317, sekitar **32 kali** nilai tanpa disorder.
- Kenaikan berlangsung **landai, tanpa lonjakan** pada $W$ tertentu.
- Rapat probabilitas keadaan dasar menurun beberapa orde besar di sekitar pusat lokalisasi (lokalisasi eksponensial).

### 2. Validasi numerik: solver tridiagonal vs dense vs `eigsh`

Satu sampel disorder, $W = 2$ (waktu dari mesin penulis jurnal; **bergantung perangkat keras**):

| $N$ | Dense (ms) | Tridiag. (ms) | `eigsh`, k=10 (ms) | Selisih IPR |
| --- | --- | --- | --- | --- |
| 200 | 47,0 | 16,1 | 35,3 | 0 |
| 1000 | 1310,0 | 105,3 | 127,6 | 1,4×10⁻¹⁷ |
| 2000 | 3365,7 | 182,9 | 50,0 | 1,4×10⁻¹⁷ |

- Residu $\|H\psi - E\psi\|$ berorde $10^{-14}$–$10^{-15}$ dan ortogonalitas berorde $10^{-15}$ untuk kedua metode: hasilnya setara.
- Solver tridiagonal sekitar 2,9× (N=200), 12× (N=1000), dan 18× (N=2000) lebih cepat daripada dense.
- `eigsh` hanya lebih cepat pada N=2000 dan tidak cocok di sini karena IPR dirata-ratakan terhadap **seluruh** keadaan eigen.

## Batas Keberlakuan

- Satu ukuran sistem ($N = 200$), satu amplitudo kuasiperiodik ($V_0 = 0{,}5\,t_0$), dan 20 sampel per $W$.
- Kedalaman kisi ($s = 10\,E_R$) dan panjang gelombang ($\lambda_1 = 1064$ nm) adalah **nilai contoh** untuk konversi ke satuan fisis ⁷Li, bukan nilai dari eksperimen tertentu.
- Rapat probabilitas pada Gambar (b) hanya menunjukkan keadaan dasar pada satu realisasi disorder, sehingga bersifat ilustratif. Kesimpulan kuantitatif bersandar pada ⟨IPR⟩ seluruh keadaan eigen.
- Perbandingan dengan penelitian lain bersifat kualitatif.

Pengembangan lanjutan: variasi $N$, $V_0$ (termasuk sekitar $V_0/t_0 = 2$), dan jumlah sampel; penentuan parameter kisi yang sesuai eksperimen.

## Tim

Mata Kuliah **Fisika Komputasi** (2026)
Program Studi Fisika, FPMIPA, **Universitas Pendidikan Indonesia (UPI)**

Dosen pengampu: Prof. Dr. Lilik Hasanah, M.Si. dan Mohammad Dharul Asmawan, M.Si.

- Nayla Apriliani
- Hanifah Durrotul Laili
- Muhamad Umar Ma'ruf
- Adzhani Puspita Pratami

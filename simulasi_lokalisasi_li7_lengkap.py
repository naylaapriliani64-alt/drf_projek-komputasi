"""
Pengaruh disorder acak terhadap lokalisasi gelombang pada kisi kuasiperiodik 1D (7Li)
===================================================================================
Satu file berisi: (1) simulasi utama + Gambar 1 + Tabel 2-3,
                  (2) analisis kinerja, akurasi, dan fisis + Gambar 2-4 + Tabel 5-9.

Model: tight-binding Aubry-Andre + disorder (rujukan: Modugno, 2009)

    H = -t0 sum(|i><i+1| + h.c.) + sum V_i |i><i|
    V_i = V0 cos(2 pi beta i + phi) + eps_i,   eps_i ~ U(-W/2, W/2)

Cara menjalankan:
    python simulasi_lokalisasi_li7_lengkap.py              # semuanya (sekitar 3 menit)
    python simulasi_lokalisasi_li7_lengkap.py --cepat      # tanpa N = 3000 dan 4000 (sekitar 1,5 menit)
    python simulasi_lokalisasi_li7_lengkap.py --simulasi   # hanya simulasi utama + Gambar 1 (sekitar 30 detik)
    python simulasi_lokalisasi_li7_lengkap.py --tanpa-layar # simpan PNG saja, tanpa jendela grafik

Gambar yang tersimpan di folder results/: hasil_li7.png (Gambar 1), gambar2_kinerja.png, gambar3_akurasi.png, gambar4_fisis.png
"""
import argparse
import os
import time
import tracemalloc

# Satu thread BLAS agar waktu komputasi sesuai Tabel 4 dan dapat dibandingkan
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys

import matplotlib

# Mode tanpa layar (Agg) HANYA dipakai di Linux tanpa display (server) atau bila diminta lewat
# --tanpa-layar. Di Windows/macOS/Spyder/Jupyter grafik ditampilkan di jendela dan tetap disimpan.
if "--tanpa-layar" in sys.argv or (
    sys.platform.startswith("linux")
    and not os.environ.get("DISPLAY")
    and not os.environ.get("WAYLAND_DISPLAY")
    and not os.environ.get("MPLBACKEND")
):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh

# Semua gambar disimpan di folder results/ (dibuat otomatis di folder tempat program dijalankan)
FOLDER_HASIL = "results"
os.makedirs(FOLDER_HASIL, exist_ok=True)

# ======================================================================================
# BAGIAN A. SIMULASI UTAMA (Kode Program 1): Tabel 2, Gambar 1, Tabel 3
# ======================================================================================

# ---------------- 1. Parameter fisik Litium-7 ----------------
H_PLANCK = 6.62607015e-34        # J s
AMU = 1.66053906660e-27          # kg
M_LI = 7.016 * AMU               # massa 7Li
LAMBDA1 = 1064e-9                # panjang gelombang kisi utama (m), contoh
BETA = (np.sqrt(5) - 1) / 2      # rasio lambda1/lambda2
LAMBDA2 = LAMBDA1 / BETA         # panjang gelombang kisi kedua (m)
S_KISI = 10.0                    # kedalaman kisi utama dalam E_R (ASUMSI, sesuaikan)

# ---------------- 2. Parameter simulasi (satuan t0) ----------------
N = 200
T0 = 1.0
V0 = 0.5
PHI = 0.0
W_LIST = np.linspace(0, 5, 26)
M = 20                           # jumlah sampel disorder
SEED = 12345                     # agar hasil dapat direproduksi


def energi_recoil_hz():
    """E_R / h = h / (2 m lambda^2)."""
    return H_PLANCK / (2 * M_LI * LAMBDA1**2)


def tunneling_dalam_er(s, n_g=15, n_q=201):
    """t0/E_R dari lebar pita terendah kisi V(x) = s E_R sin^2(k x)."""
    g = np.arange(-n_g, n_g + 1)
    off = np.full(len(g) - 1, -s / 4)
    pita = [
        eigh_tridiagonal((q + 2 * g) ** 2 + s / 2, off, eigvals_only=True,
                         select="i", select_range=(0, 0))[0]
        for q in np.linspace(-1, 1, n_q)
    ]
    return (max(pita) - min(pita)) / 4


def hamiltonian(W, rng):
    """Hamiltonian tridiagonal: hanya disimpan diagonal d dan off-diagonal e."""
    i = np.arange(N)
    d = V0 * np.cos(2 * np.pi * BETA * i + PHI) + rng.uniform(-W / 2, W / 2, N)
    e = np.full(N - 1, -T0)
    return d, e


def hitung_ipr(psi):
    """IPR tiap keadaan eigen (psi ternormalisasi, per kolom)."""
    return np.sum(np.abs(psi) ** 4, axis=0)


def sapu_disorder():
    rng = np.random.default_rng(SEED)
    rata, galat = [], []
    for W in W_LIST:
        sampel = []
        for _ in range(M):
            _, psi = eigh_tridiagonal(*hamiltonian(W, rng))
            sampel.append(hitung_ipr(psi).mean())
        rata.append(np.mean(sampel))
        galat.append(np.std(sampel, ddof=1) / np.sqrt(M))
    return np.array(rata), np.array(galat)


def bandingkan_solver(ukuran=(200, 1000, 2000), W=2.0, ulang=3):
    """Waktu, residu, dan ortogonalitas: dense vs tridiagonal vs eigsh."""
    def ukur(f):
        f()  # pemanasan: panggilan pertama memuat pustaka/cache sehingga jauh lebih lambat
        waktu = []
        for _ in range(ulang):
            t = time.perf_counter()
            hasil = f()
            waktu.append(time.perf_counter() - t)
        return hasil, 1000 * np.median(waktu)  # median ulang kali (sesuai Tabel 4)

    print("\nPerbandingan solver (satu sampel, W = 2)")
    print(f"{'N':>5} {'dense':>9} {'tridiag':>9} {'nilai':>9} {'eigsh10':>9}"
          f" {'residu d/t':>17} {'ortho d/t':>17} {'selisih IPR':>12}")
    rng = np.random.default_rng(SEED)
    for n in ukuran:
        d = V0 * np.cos(2 * np.pi * BETA * np.arange(n) + PHI) + rng.uniform(-W / 2, W / 2, n)
        e = np.full(n - 1, -T0)
        H = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
        Hs = diags([e, d, e], [-1, 0, 1], format="csc")

        (E1, P1), t1 = ukur(lambda: np.linalg.eigh(H))
        (E2, P2), t2 = ukur(lambda: eigh_tridiagonal(d, e))
        _, t3 = ukur(lambda: eigh_tridiagonal(d, e, eigvals_only=True))
        _, t4 = ukur(lambda: eigsh(Hs, k=10, which="SA"))

        res = [np.max(np.linalg.norm(H @ P - P * E, axis=0)) for E, P in ((E1, P1), (E2, P2))]
        ort = [np.max(np.abs(P.T @ P - np.eye(n))) for P in (P1, P2)]
        beda = abs(hitung_ipr(P1).mean() - hitung_ipr(P2).mean())
        print(f"{n:>5} {t1:>7.1f}ms {t2:>7.1f}ms {t3:>7.1f}ms {t4:>7.1f}ms"
              f" {res[0]:>8.1e}/{res[1]:.1e} {ort[0]:>8.1e}/{ort[1]:.1e} {beda:>12.1e}")


def jalankan_simulasi():
    """Simulasi utama: parameter 7Li, Tabel 2, Gambar 1, dan Tabel 3."""
    er = energi_recoil_hz()
    t0_hz = tunneling_dalam_er(S_KISI) * er
    print("Parameter Litium-7")
    print(f"  lambda1 = {LAMBDA1*1e9:.0f} nm, lambda2 = {LAMBDA2*1e9:.0f} nm")
    print(f"  E_R/h   = {er/1e3:.2f} kHz")
    print(f"  t0/h    = {t0_hz:.0f} Hz  (kedalaman kisi s = {S_KISI:g} E_R)")
    print(f"  V0/h    = {V0*t0_hz:.0f} Hz")
    print(f"  hbar/t0 = {1e3/(2*np.pi*t0_hz):.3f} ms")

    rata, galat = sapu_disorder()
    print(f"\n{'W/t0':>5} {'W/h (Hz)':>10} {'<IPR>':>8} {'galat':>8}")
    for W, r, g in zip(W_LIST, rata, galat):
        print(f"{W:>5.1f} {W*t0_hz:>10.0f} {r:>8.4f} {g:>8.4f}")

    # ---------------- Grafik ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.errorbar(W_LIST, rata, yerr=galat, fmt="o-", markersize=4, capsize=3,
                 label=r"$\langle$IPR$\rangle \pm \sigma/\sqrt{M}$")
    ax1.axhline(1 / N, color="gray", linestyle="--", label="Batas menyebar 1/N")
    ax1.set_xlabel(r"Kekuatan disorder $W/t_0$")
    ax1.set_ylabel("Rata-rata IPR")
    ax1.set_title(r"Pengaruh disorder terhadap lokalisasi ($^7$Li)")
    atas = ax1.secondary_xaxis("top", functions=(lambda w: w * t0_hz / 1e3,
                                                 lambda f: f * 1e3 / t0_hz))
    atas.set_xlabel("W/h (kHz)")
    ax1.grid(True)
    ax1.legend(loc="center right")
    ax1.text(0.03, 0.95, "(a)", transform=ax1.transAxes, fontweight="bold", va="top")

    # Rapat probabilitas keadaan dasar, posisi dalam mikrometer (d = lambda1/2)
    x = np.arange(N) * LAMBDA1 / 2 * 1e6
    for W in (0.0, 2.0, 5.0):
        _, psi = eigh_tridiagonal(*hamiltonian(W, np.random.default_rng(SEED)),
                                  select="i", select_range=(0, 0))
        ax2.semilogy(x, np.abs(psi[:, 0]) ** 2 + 1e-30, label=f"W = {W:g} t0")
    ax2.set_ylim(1e-12, 1)
    ax2.set_xlabel(r"Posisi x ($\mu$m)")
    ax2.set_ylabel(r"$|\psi_0(x)|^2$")
    ax2.set_title("Keadaan dasar (satu realisasi disorder)")
    ax2.grid(True)
    ax2.legend(loc="lower left")
    ax2.text(0.03, 0.95, "(b)", transform=ax2.transAxes, fontweight="bold", va="top")

    fig.tight_layout()
    fig.savefig(os.path.join(FOLDER_HASIL, "hasil_li7.png"), dpi=300)

    bandingkan_solver()
    return rata, galat, t0_hz


# ======================================================================================
# BAGIAN B. ANALISIS KINERJA, AKURASI, DAN FISIS (Subbab 3.3-3.5): Tabel 5-9, Gambar 2-4
# ======================================================================================

N_PROYEK = N  # ukuran sistem proyek (200)
W_UJI = 2.0
ULANG = 3  # median tiga ulangan (Tabel 4)


# ----------------------------------------------------------------------------------------
# Alat bantu
# ----------------------------------------------------------------------------------------
def bangun(n, W, rng, v0=V0):
    """Diagonal d dan luar-diagonal e Hamiltonian tridiagonal ukuran n."""
    i = np.arange(n)
    d = v0 * np.cos(2 * np.pi * BETA * i + PHI) + rng.uniform(-W / 2, W / 2, n)
    return d, np.full(n - 1, -T0)


def median_ms(f, ulang=ULANG):
    f()  # pemanasan
    t = []
    for _ in range(ulang):
        a = time.perf_counter()
        f()
        t.append(time.perf_counter() - a)
    return 1000 * np.median(t)


def puncak_mib(f):
    tracemalloc.start()
    f()
    puncak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return puncak / 2**20


def ipr_rata(n, W, M_, rng):
    """Rata-rata IPR terhadap M_ sampel; mengembalikan (rata, galat baku rata-rata)."""
    s = []
    for _ in range(M_):
        _, p = eigh_tridiagonal(*bangun(n, W, rng))
        s.append(hitung_ipr(p).mean())
    return np.mean(s), (np.std(s, ddof=1) / np.sqrt(M_) if M_ > 1 else 0.0)


def eksponen(n, t, n_min=800):
    m = np.asarray(n) >= n_min
    return np.polyfit(np.log(np.asarray(n)[m]), np.log(np.asarray(t)[m]), 1)[0]


def judul(teks):
    print("\n" + "=" * 100 + f"\n{teks}\n" + "=" * 100)


# ----------------------------------------------------------------------------------------
# 3.3  Biaya komputasi (Tabel 5, Gambar 2)
# ----------------------------------------------------------------------------------------
def biaya_komputasi(ukuran):
    judul("Tabel 5. Waktu (ms) dan memori puncak (MiB) satu sampel pada W = 2")
    print(f"{'N':>5} {'Dense':>9} {'Tridiag.':>9} {'Nilai saja':>10} {'eigsh':>8} {'IPR':>8}"
          f" {'Mem dense':>10} {'Mem tridiag':>11}")
    h = {k: [] for k in ("dense", "tri", "nilai", "eigsh", "ipr", "m_dense", "m_tri")}
    batas = {"residu": 0.0, "ortho": 0.0}
    for n in ukuran:
        d, e = bangun(n, W_UJI, np.random.default_rng(SEED))
        H = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
        Hs = diags([e, d, e], [-1, 0, 1], format="csc")
        ul = 1 if n >= 3000 else ULANG
        t_dense = median_ms(lambda: np.linalg.eigh(H), ul)
        t_tri = median_ms(lambda: eigh_tridiagonal(d, e), ul)
        t_val = median_ms(lambda: eigh_tridiagonal(d, e, eigvals_only=True), ul)
        t_eigsh = median_ms(lambda: eigsh(Hs, k=10, which="SA"), ul)
        _, P = eigh_tridiagonal(d, e)
        t_ipr = median_ms(lambda: hitung_ipr(P), ul)
        m_dense = puncak_mib(lambda: np.linalg.eigh(np.diag(d) + np.diag(e, 1) + np.diag(e, -1)))
        m_tri = puncak_mib(lambda: eigh_tridiagonal(d, e))
        E, P = eigh_tridiagonal(d, e)
        batas["residu"] = max(batas["residu"], np.max(np.linalg.norm(Hs @ P - P * E, axis=0)))
        batas["ortho"] = max(batas["ortho"], np.max(np.abs(P.T @ P - np.eye(n))))
        for k, v in zip(h, (t_dense, t_tri, t_val, t_eigsh, t_ipr, m_dense, m_tri)):
            h[k].append(v)
        print(f"{n:>5} {t_dense:>9.1f} {t_tri:>9.1f} {t_val:>10.1f} {t_eigsh:>8.1f} {t_ipr:>8.1f}"
              f" {m_dense:>10.1f} {m_tri:>11.1f}")
    h = {k: np.array(v) for k, v in h.items()}
    ex = {k: eksponen(ukuran, h[k]) for k in ("dense", "tri", "nilai", "eigsh", "ipr")}
    print("\nEksponen skala (fit N >= 800): " + ", ".join(f"{k} ~ N^{v:.2f}" for k, v in ex.items()))
    u = np.array(ukuran)
    for n_ in (200, 800, 4000):
        if n_ in ukuran:
            j = ukuran.index(n_)
            print(f"Keunggulan tridiag. terhadap dense pada N = {n_}: {h['dense'][j] / h['tri'][j]:.1f} kali")
    print(f"Residu maks. tridiag. sampai N = {max(ukuran)}: {batas['residu']:.1e};"
          f" ortogonalitas maks.: {batas['ortho']:.1e}")
    print("Memori vektor eigen 8N^2 byte: N=1e4 -> %.0f MiB, N=2e4 -> %.1f GiB"
          % (8 * 1e8 / 2**20, 8 * 4e8 / 2**30))

    # Biaya linear terhadap M (N = 200)
    print("\nBiaya total terhadap jumlah sampel M (N = 200, W = 2):")
    for M_ in (5, 10, 20, 40, 80):
        ms = median_ms(lambda: [eigh_tridiagonal(*bangun(200, W_UJI, np.random.default_rng(SEED)))
                                for _ in range(M_)], 1)
        print(f"  M = {M_:>2}: {ms:>6.0f} ms")

    # Bottleneck (sapuan penuh N = 200 dan N = 1000)
    bag = {}
    for n, jumlah_w, M_ in ((N_PROYEK, 26, 20), (1000, 3, 5)):
        rng = np.random.default_rng(SEED)
        t = np.zeros(3)
        for W in np.linspace(0, 5, jumlah_w):
            for _ in range(M_):
                a = time.perf_counter(); d, e = bangun(n, W, rng); b = time.perf_counter()
                _, P = eigh_tridiagonal(d, e); c = time.perf_counter()
                hitung_ipr(P).mean(); z = time.perf_counter()
                t += (b - a, c - b, z - c)
        bag[n] = (t / t.sum() * 100, t.sum())
        print(f"Bottleneck N = {n}: bangun H (RNG) {bag[n][0][0]:.0f}% | eigh_tridiagonal "
              f"{bag[n][0][1]:.0f}% | hitung IPR {bag[n][0][2]:.0f}%  (total {t.sum():.2f} s)")

    # Gambar 2
    fig, ax = plt.subplots(1, 3, figsize=(10.4, 3.4))
    gaya = [("dense", "o", "#c0392b", f"dense ($\\sim N^{{{ex['dense']:.2f}}}$)"),
            ("tri", "s", "#2471b3", f"tridiag + vektor ($\\sim N^{{{ex['tri']:.2f}}}$)"),
            ("nilai", "^", "#2e8b57", f"tridiag nilai saja ($\\sim N^{{{ex['nilai']:.2f}}}$)"),
            ("eigsh", "d", "#8e44ad", "eigsh, $k$=10")]
    for k, m, c, lab in gaya:
        ax[0].loglog(u, h[k], marker=m, color=c, ms=4, label=lab)
    ax[0].set(xlabel="ukuran sistem $N$", ylabel="waktu satu sampel (ms)", title="(a) Waktu vs $N$")
    ax[0].legend(fontsize=6.5)
    ax[1].loglog(u, h["m_dense"], "o-", color="#c0392b", ms=4, label="dense")
    ax[1].loglog(u, h["m_tri"], "s-", color="#2471b3", ms=4, label="tridiag + vektor")
    ax[1].loglog(u, 8 * u**2 / 2**20, "k:", label="$8N^2$ byte (matriks vektor)")
    ax[1].set(xlabel="$N$", ylabel="memori puncak (MiB)", title="(b) Memori vs $N$")
    ax[1].legend(fontsize=6.5)
    p = bag[N_PROYEK][0]
    b = ax[2].bar(["Bangun $H$\n(RNG)", "eigh_\ntridiagonal", "hitung\nIPR"], p,
                  color=["#e59f2c", "#2471b3", "#7f8c8d"])
    for r, v in zip(b, p):
        ax[2].text(r.get_x() + r.get_width() / 2, v + 1, f"{v:.0f}%", ha="center", fontsize=7)
    ax[2].set(ylabel="porsi waktu (%)", ylim=(0, 110),
              title=f"(c) Bottleneck, $N$=200 ({bag[N_PROYEK][1]:.1f} s)")
    fig.tight_layout()
    fig.savefig(os.path.join(FOLDER_HASIL, "gambar2_kinerja.png"), dpi=300)
    return h


# ----------------------------------------------------------------------------------------
# 3.4  Akurasi (Tabel 6-8, Gambar 3)
# ----------------------------------------------------------------------------------------
def rantai_bebas(ukuran):
    judul("Tabel 6. Galat solver tridiagonal terhadap solusi analitik rantai bebas (V0 = W = 0)")
    print(f"{'N':>5} {'maks|E-Eeksak|':>15} {'maks|psi-psi eksak|':>20} {'IPR eksak':>10}"
          f" {'IPR numerik':>12} {'galat rel. IPR':>15}")
    for n in ukuran:
        E, P = eigh_tridiagonal(np.zeros(n), np.full(n - 1, -T0))
        k = np.arange(1, n + 1)[:, None]
        i = np.arange(1, n + 1)[None, :]
        E_ex = -2 * T0 * np.cos(np.arange(1, n + 1) * np.pi / (n + 1))
        # k*i mod 2(N+1) dihitung dalam bilangan bulat: sin() dengan argumen ~1e4 rad bila tidak
        # direduksi kehilangan ~1e-12 presisi dan bisa dikira galat solver
        P_ex = np.sqrt(2 / (n + 1)) * np.sin(np.pi * ((k * i) % (2 * (n + 1))) / (n + 1)).T  # kolom = keadaan
        tanda = np.sign(np.sum(P * P_ex, axis=0))  # fase global eigenvektor bebas
        ipr_ex, ipr_num = 3 / (2 * (n + 1)), hitung_ipr(P).mean()
        print(f"{n:>5} {np.max(np.abs(E - E_ex)):>15.1e} {np.max(np.abs(P * tanda - P_ex)):>20.1e}"
              f" {ipr_ex:>10.5f} {ipr_num:>12.5f} {abs(ipr_num - ipr_ex) / ipr_ex:>15.1e}")


def lyapunov(v0, W, E, L, rantai=1, rng=None):
    """Eksponen Lyapunov dari matriks transfer psi_{i+1} = (V_i - E)/t0 psi_i - psi_{i-1}."""
    rng = rng or np.random.default_rng(SEED)
    a = np.ones(rantai)
    b = np.zeros(rantai)
    log_norma = np.zeros(rantai)
    for i in range(L):
        V = v0 * np.cos(2 * np.pi * BETA * i + PHI) + (rng.uniform(-W / 2, W / 2, rantai) if W else 0.0)
        a, b = (V - E) / T0 * a - b, a
        if i % 20 == 19:
            n = np.hypot(a, b)
            log_norma += np.log(n)
            a, b = a / n, b / n
    return np.mean(log_norma + np.log(np.hypot(a, b))) / L


def uji_lyapunov():
    judul("Tabel 7. Eksponen Lyapunov: Aubry-Andre (W = 0) dan Thouless (V0 = 0, E = t0)")
    print("Aubry-Andre murni (E = 0, L = 2e5):")
    print(f"{'V0/t0':>6} {'gamma analitik':>15} {'gamma numerik':>14}")
    gam_num = {}
    for v0 in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
        g = max(lyapunov(v0, 0.0, 0.0, 200_000), 0.0)  # gamma >= 0; negatif ~1e-6 = galat pembulatan
        gam_num[v0] = g
        print(f"{v0:>6.1f} {max(0, np.log(v0 / 2)):>15.4f} {g:>14.4f}")
    print("\nTeori gangguan Thouless (E = t0, 200 rantai x 1e5 situs):")
    print(f"{'W/t0':>6} {'gamma analitik':>15} {'gamma numerik':>14} {'selisih (%)':>12}")
    for W in (0.5, 1.0, 1.5, 2.0):
        ana = W**2 / (24 * (4 * T0**2 - 1.0))
        num = lyapunov(0.0, W, 1.0, 100_000, rantai=200, rng=np.random.default_rng(SEED))
        print(f"{W:>6.1f} {ana:>15.4f} {num:>14.4f} {100 * abs(num - ana) / ana:>12.1f}")
    return gam_num


def konvergensi():
    judul("Tabel 8. Konvergensi <IPR> terhadap N (M = 20; N = 3200 memakai M = 10)")
    ukuran = (50, 100, 200, 400, 800, 1600, 3200)
    Ws = (0.0, 0.5, 1.0, 2.0, 5.0)
    hasil = {}
    for W in Ws:
        hasil[W] = [ipr_rata(n, W, 10 if n == 3200 else 20, np.random.default_rng(SEED)) for n in ukuran]
    print(f"{'W/t0':>5} {'xi':>6} {'N/xi(200)':>10} {'IPR(200)':>9} {'IPR(800)':>9} {'IPR(3200)':>10} {'Penyimpangan':>13}")
    for W in Ws:
        xi = 72 / W**2 if W else np.inf
        r = dict(zip(ukuran, (h[0] for h in hasil[W])))
        sim = f"{100 * abs(r[200] - r[3200]) / r[3200]:.1f}%" if W else "--"
        print(f"{W:>5.1f} {xi:>6.1f} {200 / xi:>10.1f} {r[200]:>9.4f} {r[800]:>9.4f} {r[3200]:>10.4f} {sim:>13}")
    print(f"\nW = 0: N * <IPR> pada N = 200..3200 = "
          + ", ".join(f"{n * hasil[0.0][ukuran.index(n)][0]:.2f}" for n in (200, 800, 3200)))
    return ukuran, Ws, hasil


def konvergensi_M(kelompok=40):
    judul("Konvergensi galat baku rata-rata terhadap jumlah sampel M (N = 200, 40 kelompok independen)")
    daftar_M = (2, 5, 10, 20, 40, 80)
    hasil = {}
    for W in (1.0, 2.0, 5.0):
        rng = np.random.default_rng(SEED)
        # 40 kelompok x 80 sampel; kelompok berukuran M memakai M sampel pertama tiap kelompok
        S = np.array([[hitung_ipr(eigh_tridiagonal(*bangun(N_PROYEK, W, rng))[1]).mean()
                       for _ in range(max(daftar_M))] for _ in range(kelompok)])
        sd_kel = np.array([np.std(S[:, :m].mean(axis=1), ddof=1) for m in daftar_M])
        sd_teori = np.array([np.std(S[:, :m], ddof=1) / np.sqrt(m) for m in daftar_M])
        hasil[W] = (sd_kel, sd_teori, S[:, :20].mean())
    print(f"{'W':>4}  " + "  ".join(f"M={m:<3}" for m in daftar_M) + "   kemiringan   galat rel. M=20   M untuk <=1%")
    for W, (sd, st, ipr20) in hasil.items():
        miring = np.polyfit(np.log(daftar_M), np.log(sd), 1)[0]
        rel = st[daftar_M.index(20)] / ipr20
        print(f"{W:>4.0f}  " + "  ".join(f"{v:.4f}" for v in sd)
              + f"   {miring:>9.2f}   {100 * rel:>13.1f}%   {int(np.ceil(20 * (rel / 0.01) ** 2)):>10}")
    print("Catatan: kemiringan dari hanya 40 kelompok berfluktuasi sekitar +-0,05; teori CLT = -0,5.")
    return daftar_M, hasil


# ----------------------------------------------------------------------------------------
# 3.5  Aspek fisis (Tabel 9, Gambar 4)
# ----------------------------------------------------------------------------------------
def aspek_fisis(rata, galat, t0_hz):
    judul("Tabel 9. Uji kekekalan dan batas fisis satu realisasi (N = 200)")
    n = N_PROYEK
    print(f"{'W':>3} {'maks|‖psi‖-1|':>14} {'galat sum E':>12} {'galat sum E^2':>14} {'[Emin; Emax]':>18}"
          f" {'Batas Gershgorin':>20} {'PN':>7} {'Ukuran (um)':>12}")
    for W in (0.0, 2.0, 5.0):
        d, e = bangun(n, W, np.random.default_rng(SEED))
        E, P = eigh_tridiagonal(d, e)
        j = int(np.argmin(np.abs(W_LIST - W)))
        PN = 1 / rata[j]  # bilangan partisipasi dari <IPR> sapuan (Tabel 2)
        print(f"{W:>3.0f} {np.max(np.abs(np.linalg.norm(P, axis=0) - 1)):>14.1e}"
              f" {abs(E.sum() - d.sum()):>12.1e}"
              f" {abs((E**2).sum() - ((d**2).sum() + 2 * (n - 1) * T0**2)) / (E**2).sum():>14.1e}"
              f" {f'[{E[0]:.2f}; {E[-1]:.2f}]':>18}"
              f" {f'[{d.min() - 2 * T0:.2f}; {d.max() + 2 * T0:.2f}]':>20} {PN:>7.1f} {PN * LAMBDA1 / 2 * 1e6:>12.1f}")
        assert E[0] >= d.min() - 2 * T0 and E[-1] <= d.max() + 2 * T0

    # IPR terhadap energi (Gambar 4c)
    print("\nIPR terhadap energi (N = 1000, 10 sampel):")
    energi = {}
    for W in (1.0, 2.0, 5.0):
        rng = np.random.default_rng(SEED)
        Es, Is = [], []
        for _ in range(10):
            E, P = eigh_tridiagonal(*bangun(1000, W, rng))
            Es.append(E); Is.append(hitung_ipr(P))
        Es, Is = np.concatenate(Es), np.concatenate(Is)
        cacah, tepi = np.histogram(Es, bins=30)  # 30 bin energi pada [Emin, Emax] tiap W
        idx = np.digitize(Es, tepi[:-1])
        ada = cacah > 0
        pusat = ((tepi[:-1] + tepi[1:]) / 2)[ada]
        rata_bin = np.array([Is[idx == k + 1].mean() for k in range(30) if ada[k]])
        energi[W] = (pusat, rata_bin)
        print(f"  W = {W:g}: IPR tepi pita / pusat pita = "
              f"{rata_bin[[0, -1]].mean() / rata_bin[len(rata_bin) // 2 - 1:len(rata_bin) // 2 + 1].min():.1f}")
    print(f"  rasio gamma Thouless E = 1,9 t0 terhadap E = 0 : {4 / (4 - 1.9**2):.1f}")

    # Asimtotik W >> t0 (Gambar 4d)
    print("\nAsimtotik W >> t0 (N = 200, M = 20):")
    W_besar = np.array([0.5, 1, 2, 3, 5, 8, 12, 20, 30, 50])
    sim = [ipr_rata(N_PROYEK, W, 20, np.random.default_rng(SEED)) for W in W_besar]
    for W, (r, g) in zip(W_besar, sim):
        if W >= 20:
            print(f"  W = {W:>2.0f}: <IPR> = {r:.4f},  (1 - <IPR>) W = {(1 - r) * W:.1f}   (2 pi = {2 * np.pi:.2f})")

    # Gambar 4
    fig, ax = plt.subplots(2, 2, figsize=(8.6, 5.7))
    a = ax[0, 0]
    a.errorbar(W_LIST, rata, yerr=galat, fmt="o-", ms=3, capsize=2, color="#2471b3",
               label=r"$\langle$IPR$\rangle \pm \sigma/\sqrt{M}$")
    a.axhline(3 / (2 * (N_PROYEK + 1)), color="gray", ls="--", lw=1, label="rantai bebas $3/2(N+1)$")
    a.set(xlabel="$W/t_0$", ylabel=r"$\langle$IPR$\rangle$", title="(a) Lokalisasi terhadap kekuatan disorder")
    a.legend(fontsize=7)
    b = ax[0, 1]
    x = np.arange(N_PROYEK) * LAMBDA1 / 2 * 1e6
    for W, c in zip((0.0, 2.0, 5.0), ("#2e8b57", "#2471b3", "#c0392b")):
        _, psi = eigh_tridiagonal(*bangun(N_PROYEK, W, np.random.default_rng(SEED)),
                                  select="i", select_range=(0, 0))
        b.semilogy(x, psi[:, 0] ** 2 + 1e-30, color=c, label=f"$W$ = {W:g} $t_0$")
    b.set(ylim=(1e-12, 1), xlabel="posisi ($\\mu$m)", ylabel="$|\\psi_0|^2$",
          title="(b) Keadaan dasar (satu realisasi)")
    b.legend(fontsize=7, ncol=3, loc="lower center")
    c_ = ax[1, 0]
    for W, c in zip((1.0, 2.0, 5.0), ("#2e8b57", "#2471b3", "#c0392b")):
        c_.semilogy(*energi[W], "o-", ms=3, color=c, label=f"$W$ = {W:g}")
    c_.set(xlabel="energi eigen $E/t_0$", ylabel="IPR per keadaan", title="(c) IPR terhadap energi ($N$=1000)")
    c_.legend(fontsize=7)
    d_ = ax[1, 1]
    d_.errorbar(W_besar, [s[0] for s in sim], yerr=[s[1] for s in sim], fmt="o-", ms=4, capsize=2,
                color="#2471b3", label="simulasi")
    ww = np.linspace(8, 60, 100)
    d_.plot(ww, 1 - 2 * np.pi * T0 / ww, "r--", lw=1, label="asimtotik $1-2\\pi t_0/W$")
    d_.axhline(1, color="k", ls=":", lw=1, label="batas situs tunggal")
    d_.set(xscale="log", ylim=(0, 1.08), xlabel="$W/t_0$", ylabel=r"$\langle$IPR$\rangle$",
           title="(d) Perilaku asimtotik $W \\gg t_0$")
    d_.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FOLDER_HASIL, "gambar4_fisis.png"), dpi=300)


def gambar3(ukuran, Ws, hasil, daftar_M, hasil_M, gam_num):
    fig, ax = plt.subplots(1, 3, figsize=(10.4, 3.4))
    for W, m, c in zip(Ws, "osv^d", ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd")):
        ax[0].errorbar(ukuran, [h[0] for h in hasil[W]], yerr=[h[1] for h in hasil[W]], marker=m, ms=4,
                       lw=1, capsize=2, color=c, label=f"$W$={W:g}")
    ax[0].axvline(N_PROYEK, color="k", ls=":", lw=1)
    ax[0].set(xscale="log", yscale="log", xlabel="$N$", ylabel=r"$\langle$IPR$\rangle$",
              title="(a) Konvergensi terhadap $N$")
    ax[0].legend(fontsize=6.5)
    for (W, (sd, st, _)), m, c in zip(hasil_M.items(), "os^", ("#1f77b4", "#ff7f0e", "#2ca02c")):
        ax[1].loglog(daftar_M, sd, m, color=c, ms=5, label=f"$W$={W:g}")
        ax[1].loglog(daftar_M, st, "--", color=c, lw=1)
    ax[1].plot([], [], "k--", lw=1, label=r"teori $\sigma/\sqrt{M}$")
    ax[1].set(xlabel="jumlah sampel $M$", ylabel=r"galat baku rata-rata $\langle$IPR$\rangle$",
              title="(b) Konvergensi terhadap $M$")
    ax[1].set_xticks(daftar_M, [str(m) for m in daftar_M])
    ax[1].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())  # hilangkan tick minor log yang bertumpuk
    ax[1].legend(fontsize=6.5)
    vv = np.linspace(0, 4, 200)
    ax[2].plot(vv, np.maximum(0, np.log(np.maximum(vv, 1e-9) / 2)), "k-", lw=1,
               label=r"analitik $\max(0,\ln\frac{V_0}{2t_0})$")
    ax[2].plot(list(gam_num), list(gam_num.values()), "o", ms=5, color="#1f77b4", label="matriks transfer")
    ax[2].set(xlabel="$V_0/t_0$ ($W$=0)", ylabel="eksponen Lyapunov $\\gamma$",
              title="(c) Validasi vs solusi analitik")
    ax[2].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FOLDER_HASIL, "gambar3_akurasi.png"), dpi=300)


# ======================================================================================
# PROGRAM UTAMA
# ======================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cepat", action="store_true", help="lewati N = 3000 dan 4000 pada uji biaya komputasi")
    ap.add_argument("--simulasi", action="store_true", help="hanya simulasi utama (Bagian A)")
    ap.add_argument("--tanpa-layar", action="store_true", help="jangan tampilkan grafik, hanya simpan PNG")
    args = ap.parse_args()

    rata, galat, t0_hz = jalankan_simulasi()  # Bagian A
    if not args.simulasi:                      # Bagian B
        plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif",
                             "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})
        ukuran = [100, 200, 400, 800, 1200, 1600, 2000] + ([] if args.cepat else [3000, 4000])
        biaya_komputasi(ukuran)
        rantai_bebas((50, 200, 800, 3200))
        gam_num = uji_lyapunov()
        ukuran_n, Ws, hasil = konvergensi()
        daftar_M, hasil_M = konvergensi_M()
        gambar3(ukuran_n, Ws, hasil, daftar_M, hasil_M, gam_num)
        aspek_fisis(rata, galat, t0_hz)
        print("\nGambar tersimpan di folder results/: hasil_li7.png, gambar2_kinerja.png, gambar3_akurasi.png, gambar4_fisis.png")
    # Tampilkan semua grafik (Gambar 1-4) dalam jendela; dilewati bila tanpa layar
    # (jangan memakai pengecekan "agg" in nama: TkAgg dan QtAgg juga memuat kata agg)
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
    else:
        print("Backend matplotlib:", matplotlib.get_backend(), "-> grafik tidak ditampilkan, hanya disimpan sebagai PNG")


if __name__ == "__main__":
    main()

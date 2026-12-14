"""
Pengaruh disorder acak terhadap lokalisasi gelombang pada kisi kuasiperiodik 1D
Sistem atom: Litium-7 (model satu partikel, interaksi ~ 0)
Model: tight-binding Aubry-Andre + disorder (rujukan: Modugno, 2009)

    H = -t0 sum(|i><i+1| + h.c.) + sum V_i |i><i|
    V_i = V0 cos(2 pi beta i + phi) + eps_i,   eps_i ~ U(-W/2, W/2)
"""
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh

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
        waktu = []
        for _ in range(ulang):
            t = time.perf_counter()
            hasil = f()
            waktu.append(time.perf_counter() - t)
        return hasil, 1000 * np.mean(waktu)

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


def main():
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
    ax1.legend()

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
    ax2.legend()

    fig.tight_layout()
    fig.savefig("hasil_li7.png", dpi=150)

    bandingkan_solver()
    plt.show()


if __name__ == "__main__":
    main()

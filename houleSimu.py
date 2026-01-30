import numpy as np
import matplotlib.pyplot as plt
import math

g = 9.81
m = 0.05
Z0 = 80
pi = math.pi
T = 10
dx = 1
Hm0 = 5

l0 = (g*T**2)/(2*pi)
L = 3*l0

def profondeur(X):
    return -m * X + 80

def compute_lambdas(D):
    n = np.size(D)
    lambdas = np.zeros(n)
    for i in range(n):
        lam = l0
        for _ in range(50):
            lam = l0 * np.tanh((2 * pi * D[i] / lam))
        lambdas[i] = lam
    return lambdas

def amp_param(d, lambdas):
    k = 2*pi/lambdas
    Ks = (np.tanh(k*d)*(1+((2*k*d)/np.sinh(2*k*d))))**(-0.5)
    return Hm0*Ks

def _n(x_max, dx_local=None):
    if dx_local is None:
        dx_local = dx
    X = np.arange(0, x_max, dx_local)
    D = profondeur(X)
    lambdas = compute_lambdas(D)
    H = amp_param(D, lambdas)
    phase = 2 * pi * np.cumsum(1 / lambdas) * dx_local
    n = (H / 2) * np.sin(phase)
    return n, lambdas

def spectrogramme(n, L_win_size, dx_local, dxprime):
    """
    Construit le spectrogramme par fenêtre glissante.
    Retourne les positions xprime, les fréquences spatiales, et le tableau 2D spectro.
    """
    N = len(n)
    L_win = int(L_win_size / dx_local)
    step  = max(1, int(dxprime / dx_local))

    x_start = L_win // 2
    x_end   = N - L_win // 2
    xprime  = np.arange(x_start, x_end, step)

    freqs   = np.fft.rfftfreq(L_win, d=dx_local)
    spectro = np.zeros((len(xprime), len(freqs)))

    for j, xc in enumerate(xprime):
        fenetre = n[xc - L_win//2 : xc + L_win//2]
        fft_vals = np.fft.rfft(fenetre)
        spectro[j, :] = np.abs(fft_vals) / L_win

    return xprime * dx_local, freqs, spectro

def lambda_from_spectro(freqs, spectro):
    """
    Extrait la longueur d'onde dominante à chaque position xprime
    en cherchant le pic de fréquence spatiale dans le spectrogramme.
    On évite f=0 (composante continue) en partant de l'indice 1.
    """
    peak_indices = np.argmax(spectro[:, 1:], axis=1) + 1
    peak_freqs   = freqs[peak_indices]
    # λ_mesuree = 1 / f_pic  (fréquence spatiale = 1/longueur d'onde)
    lambda_mesured = 1.0 / peak_freqs
    return lambda_mesured


# ─────────────────────────────────────────────
# PARTIE "POUR ALLER PLUS LOIN"
# ─────────────────────────────────────────────

def erreur_relative(lambda_th, lambda_mes):
    """
    Calcule l'erreur relative moyenne (%) entre λ théorique et λ mesuré.
    On compare sur les positions communes (xprime) en interpolant λ_th.
    """
    return np.mean(np.abs(lambda_th - lambda_mes) / lambda_th) * 100


def etude_L_sur_l0(ratios, x_max):
    """
    Fait varier L = ratio * λ0 et mesure l'erreur sur λ pour chaque ratio.

    Le spectrogramme estime λ par pic FFT. Plus L est grand, meilleure est
    la résolution fréquentielle (Δf = 1/L), donc l'erreur diminue.
    Mais une grande fenêtre moyennne sur un grand tronçon → perte de résolution spatiale.
    """
    erreurs = []
    signal, lambdas_th = _n(x_max)
    X = np.arange(0, x_max, dx)

    for ratio in ratios:
        L_test   = ratio * l0
        dxp      = max(dx, int(L_test / 4))
        xp, freqs, spectro = spectrogramme(signal, L_test, dx, dxp)

        # λ théorique interpolé aux positions xprime
        lam_th_interp = np.interp(xp, X, lambdas_th)
        lam_mes       = lambda_from_spectro(freqs, spectro)

        erreurs.append(erreur_relative(lam_th_interp, lam_mes))

    return erreurs


def etude_dx(dx_values, x_max):
    """
    Fait varier dx (pas de discrétisation spatial du signal).

    Un dx plus petit améliore la précision de la phase et de l'amplitude,
    mais augmente le coût de calcul. La FFT a une fréquence de Nyquist = 1/(2·dx),
    donc un grand dx peut aliaser le signal si λ < 2·dx.
    """
    erreurs = []
    X_ref = np.arange(0, x_max, dx_values[0])

    for dx_test in dx_values:
        signal, lambdas_th = _n(x_max, dx_local=dx_test)
        X_test = np.arange(0, x_max, dx_test)

        L_test = 3 * l0
        dxp    = max(dx_test, int(L_test / 4))
        xp, freqs, spectro = spectrogramme(signal, L_test, dx_test, dxp)

        lam_th_interp = np.interp(xp, X_test, lambdas_th)
        lam_mes       = lambda_from_spectro(freqs, spectro)

        erreurs.append(erreur_relative(lam_th_interp, lam_mes))

    return erreurs


def etude_dxprime(dxprime_values, x_max):
    """
    Fait varier dxprime (pas de glissement de la fenêtre).

    dxprime contrôle la résolution SPATIALE du spectrogramme :
    - petit dxprime → beaucoup de fenêtres → bonne résolution spatiale, mais plus de calcul
    - grand dxprime → peu de fenêtres → résolution spatiale grossière
    dxprime n'affecte PAS la résolution fréquentielle (qui dépend de L),
    donc l'erreur sur λ devrait être peu sensible à ce paramètre.
    """
    erreurs = []
    signal, lambdas_th = _n(x_max)
    X = np.arange(0, x_max, dx)

    for dxp_test in dxprime_values:
        xp, freqs, spectro = spectrogramme(signal, 3*l0, dx, dxp_test)

        lam_th_interp = np.interp(xp, X, lambdas_th)
        lam_mes       = lambda_from_spectro(freqs, spectro)

        erreurs.append(erreur_relative(lam_th_interp, lam_mes))

    return erreurs


def main():
    x_max = int(Z0 / m) - 20

    # ── Signal + spectrogramme principal ──────────────────────────────────
    signal, lambdas_th = _n(x_max)
    X = np.arange(0, x_max, dx)

    plt.figure(figsize=(12, 4))
    plt.plot(X, signal)
    plt.xlabel("Distance x (m)")
    plt.ylabel("η (m)")
    plt.title("Propagation de la houle - Shoaling")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    xp, freqs, spectro = spectrogramme(signal, 3*l0, dx, max(dx, int(3*l0/4)))
    f_max_plot = 5 / l0

    plt.figure(figsize=(12, 5))
    plt.pcolormesh(xp, freqs, spectro.T, shading='auto', cmap='inferno')
    plt.colorbar(label='Amplitude')
    plt.xlabel("Position x (m)")
    plt.ylabel("Fréquence spatiale (1/m)")
    plt.title("Spectrogramme - Fenêtre glissante (L = 3·λ₀)")
    plt.ylim(0, f_max_plot)
    plt.tight_layout()
    plt.show()

    # ── Étude 1 : erreur vs L/λ0 ──────────────────────────────────────────
    # On fait varier le ratio L/λ0 de 1 à 10
    ratios = np.arange(1, 11, 0.5)
    err_L  = etude_L_sur_l0(ratios, x_max)

    plt.figure(figsize=(8, 4))
    plt.plot(ratios, err_L, 'o-', color='steelblue')
    plt.xlabel("L / λ₀")
    plt.ylabel("Erreur relative moyenne (%)")
    plt.title("Erreur sur λ en fonction de L/λ₀")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ── Étude 2 : erreur vs dx ────────────────────────────────────────────
    # On fait varier dx de 1 à 20 m
    dx_values = [1, 2, 5, 10, 15, 20]
    err_dx    = etude_dx(dx_values, x_max)

    plt.figure(figsize=(8, 4))
    plt.plot(dx_values, err_dx, 's-', color='tomato')
    plt.xlabel("dx (m)")
    plt.ylabel("Erreur relative moyenne (%)")
    plt.title("Erreur sur λ en fonction de dx")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ── Étude 3 : erreur vs dxprime ───────────────────────────────────────
    # On fait varier dxprime de dx à L (pas de glissement de la fenêtre)
    dxprime_values = [1, 5, 10, 20, 50, 100, int(l0), int(2*l0)]
    err_dxp        = etude_dxprime(dxprime_values, x_max)

    plt.figure(figsize=(8, 4))
    plt.plot(dxprime_values, err_dxp, '^-', color='seagreen')
    plt.xlabel("dxprime (m)")
    plt.ylabel("Erreur relative moyenne (%)")
    plt.title("Erreur sur λ en fonction de dxprime")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
import numpy as np
import numpy as np
import matplotlib.pyplot as plt
from audio_signal import AudioSignal
from fourier_processor import FourierProcessor
from filters import SpectralSubtractionFilter


def compute_snr_db(clean_signal, estimate_or_noisy):
    """SNR en dB tomando clean_signal como referencia: 10*log10(||s||^2 / ||s - x||^2)."""
    s = np.asarray(clean_signal, dtype=np.float64)
    x = np.asarray(estimate_or_noisy, dtype=np.float64)
    min_len = min(len(s), len(x))
    s = s[:min_len]
    x = x[:min_len]
    noise_power = np.sum((s - x) ** 2)
    if noise_power <= 1e-15:
        return np.inf
    signal_power = np.sum(s ** 2)
    return 10.0 * np.log10(signal_power / noise_power)


def compute_rmse(clean_signal, cleaned_signal):
    s = np.asarray(clean_signal, dtype=np.float64)
    x = np.asarray(cleaned_signal, dtype=np.float64)
    min_len = min(len(s), len(x))
    return float(np.sqrt(np.mean((s[:min_len] - x[:min_len]) ** 2)))


def to_db(magnitude, floor=1e-10):
    return 20.0 * np.log10(np.maximum(np.abs(magnitude), floor))


def run_evaluation(clean_path=None, noise_path=None, alphas=(0.5, 1.0, 2.0, 3.5, 5.0)):
    if clean_path and noise_path:
        clean_audio = AudioSignal(clean_path)
        noise_audio = AudioSignal(noise_path)
        fs = clean_audio.sample_rate
        n = min(len(clean_audio.samples), len(noise_audio.samples))
        s = clean_audio.samples[:n]
        noise_raw = noise_audio.samples[:n]

        target_init_snr_db = 5.0
        current_snr = compute_snr_db(s, s + noise_raw)
        scale = 10.0 ** ((current_snr - target_init_snr_db) / 20.0)
        n_sig = noise_raw * scale
    else:
        fs = 44100
        duration = 4.0
        t = np.linspace(0.0, duration, int(fs * duration), endpoint=False)
        rng = np.random.default_rng(42)

        envelope = np.zeros_like(t)
        active = (t >= 0.35) & (t <= 3.7)
        envelope[active] = (
            0.5 * (1.0 - np.cos(2.0 * np.pi * (t[active] - 0.35) / 1.1)) * 0.4 + 0.15
        )
        s = envelope * (
            0.6 * np.sin(2.0 * np.pi * 220.0 * t)
            + 0.3 * np.sin(2.0 * np.pi * 650.0 * t)
            + 0.15 * np.sin(2.0 * np.pi * 1450.0 * t)
        )

        white = rng.standard_normal(len(t))
        low_hum = 0.6 * np.sin(2.0 * np.pi * 120.0 * t + rng.uniform(0, 2 * np.pi))
        n_sig = 0.08 * white + 0.05 * low_hum

    y = s + n_sig
    noisy_audio = AudioSignal(samples=y, sample_rate=fs)

    processor = FourierProcessor(nperseg=2048, noverlap=1024, window="hann")
    freqs, times, Zxx_noisy = processor.compute_stft(noisy_audio)

    snr_in = compute_snr_db(s, y)
    print(f"Frecuencia de muestreo: {fs} Hz | Duracion: {len(s)/fs:.2f} s")
    print(f"SNR inicial (senal limpia vs. ruidosa): {snr_in:.2f} dB")
    print(f"{'Alpha':>6} | {'SNR_out (dB)':>12} | {'dSNR (dB)':>10} | {'RMSE':>10}")
    print("-" * 48)

    snr_outs = []
    rmse_vals = []
    Zxx_best = None
    best_alpha = 2.0

    for alpha in alphas:
        filt = SpectralSubtractionFilter(noise_duration_sec=0.3, alpha=alpha)
        Zxx_clean = filt.apply(Zxx_noisy, freqs, times)
        cleaned_audio = processor.compute_istft(Zxx_clean, fs, target_length=len(s))

        snr_out = compute_snr_db(s, cleaned_audio.samples)
        dsnr = snr_out - snr_in
        rmse = compute_rmse(s, cleaned_audio.samples)

        snr_outs.append(snr_out)
        rmse_vals.append(rmse)

        print(f"{alpha:6.1f} | {snr_out:12.2f} | {dsnr:+10.2f} | {rmse:10.5f}")

        if abs(alpha - best_alpha) < 1e-6:
            Zxx_best = Zxx_clean

    if Zxx_best is None:
        filt = SpectralSubtractionFilter(noise_duration_sec=0.3, alpha=best_alpha)
        Zxx_best = filt.apply(Zxx_noisy, freqs, times)

    # Gráfica 1: SNR y RMSE en función de alpha
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(alphas, snr_outs, marker="o", label="SNR salida (dB)")
    ax1.axhline(
        snr_in, color="gray", linestyle="--", label=f"SNR entrada ({snr_in:.2f} dB)"
    )
    ax1.set_title("SNR en función de $\\alpha$")
    ax1.set_xlabel("Factor de sobre-sustracción $\\alpha$")
    ax1.set_ylabel("SNR [dB]")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(alphas, rmse_vals, marker="s", color="crimson")
    ax2.set_title("Error cuadrático medio (RMSE) frente a $s[n]$")
    ax2.set_xlabel("Factor de sobre-sustracción $\\alpha$")
    ax2.set_ylabel("RMSE")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("snr_error_vs_alpha.png", dpi=300)
    plt.close(fig)

    # Gráfica 2: Espectrogramas antes y después en dB
    db_orig = to_db(Zxx_noisy)
    db_clean = to_db(Zxx_best)
    vmax = np.max(db_orig)
    vmin = vmax - 80.0

    fig2, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    im1 = ax_a.pcolormesh(times, freqs, db_orig, shading="gouraud", vmin=vmin, vmax=vmax)
    ax_a.set_title("Espectrograma Original [dB]")
    ax_a.set_xlabel("Tiempo [s]")
    ax_a.set_ylabel("Frecuencia [Hz]")
    fig2.colorbar(im1, ax=ax_a, label="Magnitud [dB]")

    im2 = ax_b.pcolormesh(times, freqs, db_clean, shading="gouraud", vmin=vmin, vmax=vmax)
    ax_b.set_title(f"Espectrograma Filtrado ($\\alpha={best_alpha}$) [dB]")
    ax_b.set_xlabel("Tiempo [s]")
    fig2.colorbar(im2, ax=ax_b, label="Magnitud [dB]")

    fig2.tight_layout()
    fig2.savefig("spectrograms_db.png", dpi=300)
    plt.close(fig2)
    print("\nGraficas guardadas: 'snr_error_vs_alpha.png' y 'spectrograms_db.png'")


if __name__ == "__main__":
    run_evaluation()
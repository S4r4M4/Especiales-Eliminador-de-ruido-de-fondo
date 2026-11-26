import numpy as np
from scipy.signal import stft, istft
from audio_signal import AudioSignal


class FourierProcessor:
    def __init__(self, nperseg=2048, noverlap=1024, window="hann"):
        self.nperseg = nperseg      # Tamaño de la ventana de análisis
        self.noverlap = noverlap    # Solapamiento (50% -> condición COLA con Hann)
        self.window = window

    def compute_stft(self, audio_signal: AudioSignal):
        """Calcula la Transformada de Fourier de Tiempo Corto (STFT)."""
        frequencies, times, Zxx = stft(
            audio_signal.samples,
            fs=audio_signal.sample_rate,
            window=self.window,
            nperseg=self.nperseg,
            noverlap=self.noverlap,
        )
        return frequencies, times, Zxx

    def compute_istft(self, Zxx, sample_rate, target_length=None):
        """Reconstruye la señal temporal mediante la ISTFT (Overlap-Add)."""
        _, reconstructed_samples = istft(
            Zxx,
            fs=sample_rate,
            window=self.window,
            nperseg=self.nperseg,
            noverlap=self.noverlap,
        )
        if target_length is not None:
            reconstructed_samples = reconstructed_samples[:target_length]

        return AudioSignal(samples=reconstructed_samples, sample_rate=sample_rate)
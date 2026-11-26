import numpy as np


class SpectralSubtractionFilter:
    def __init__(self, noise_duration_sec=0.3, alpha=2.0):
        self.noise_duration_sec = float(noise_duration_sec)
        self.alpha = float(alpha)

    def apply(self, Zxx, frequencies, times):
        magnitude = np.abs(Zxx)
        phase = np.angle(Zxx)

        num_frames = magnitude.shape[1]
        if num_frames == 0:
            return Zxx.copy()

        if len(times) > 1 and times[-1] > 0:
            frame_rate = len(times) / times[-1]
            noise_frames = int(np.floor(self.noise_duration_sec * frame_rate))
        else:
            noise_frames = 1

        noise_frames = max(1, min(noise_frames, num_frames))

        # Perfil promedio del ruido en los primeros K tramos: forma (F, 1)
        noise_profile = np.mean(magnitude[:, :noise_frames], axis=1, keepdims=True)

        # Sustracción ponderada y rectificación de media onda
        subtracted_magnitude = magnitude - (self.alpha * noise_profile)
        cleaned_magnitude = np.maximum(subtracted_magnitude, 0.0)

        # Reconstrucción compleja preservando la fase original
        Zxx_cleaned = cleaned_magnitude * np.exp(1j * phase)
        return Zxx_cleaned


# Alias por compatibilidad con versiones anteriores
SpectralSubstractionFilter = SpectralSubtractionFilter
import numpy as np
import soundfile as sf


class AudioSignal:
    def __init__(self, file_path=None, samples=None, sample_rate=None):
        self.samples = None
        self.sample_rate = None

        if file_path is not None:
            self.load_from_file(file_path)
        elif samples is not None and sample_rate is not None:
            self.samples = np.asarray(samples, dtype=np.float64)
            self.sample_rate = int(sample_rate)

    def load_from_file(self, path):
        data, sr = sf.read(path, dtype="float64")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        self.samples = data
        self.sample_rate = int(sr)

    def save_to_file(self, path):
        if self.samples is not None and self.sample_rate is not None:
            sf.write(path, self.samples, self.sample_rate)

    def get_time_vector(self):
        if self.samples is not None and self.sample_rate is not None:
            return np.linspace(
                0.0,
                len(self.samples) / self.sample_rate,
                num=len(self.samples),
                endpoint=False,
            )
        return None
"""One fixed log-mel implementation used by training and PC inference."""
import numpy as np
import tensorflow as tf


class LogMelFrontend:
    """Convert normalized PCM to time-major log-mel features.

    Args:
        config: The frontend object from the shared run configuration.
    """
    def __init__(self, config):
        self.config = dict(config)
        self.samples = round(config["sample_rate"] * config["duration_s"])
        self.window = round(config["sample_rate"] * config["window_ms"] / 1000)
        self.hop = round(config["sample_rate"] * config["hop_ms"] / 1000)
        self.shape = (1 + (self.samples - self.window) // self.hop, config["mel_bins"], 1)
        self.mel = tf.signal.linear_to_mel_weight_matrix(
            config["mel_bins"], config["fft_length"] // 2 + 1, config["sample_rate"],
            config["lower_hz"], config["upper_hz"], dtype=tf.float32)

    def __call__(self, pcm):
        x = tf.convert_to_tensor(pcm, dtype=tf.float32)
        single = x.shape.rank == 1
        if single:
            x = x[None, :]
        if x.shape.rank != 2 or x.shape[-1] != self.samples:
            raise ValueError(f"Expected PCM shape ({self.samples},) or (N, {self.samples}).")
        tf.debugging.assert_all_finite(x, "PCM contains non-finite values")
        tf.debugging.assert_less_equal(tf.reduce_max(tf.abs(x)), 1.00001,
                                       message="Normalize signed PCM16 by 32768 before inference")
        x = tf.clip_by_value(x * (10 ** (self.config["input_gain_db"] / 20)), -1, 1)
        spectrum = tf.signal.stft(x, self.window, self.hop,
                                 fft_length=self.config["fft_length"],
                                 window_fn=tf.signal.hann_window, pad_end=False)
        power = tf.math.square(tf.abs(spectrum))
        mel = tf.linalg.matmul(power, self.mel)
        result = tf.math.log(tf.maximum(mel, self.config["log_floor"]))[..., None]
        result = np.array(result, dtype=np.float32, copy=True)
        return result[0] if single else result

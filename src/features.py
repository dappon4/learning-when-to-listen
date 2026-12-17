"""Causal log-mel prefix features and an optional frozen timbre adapter."""

from functools import lru_cache

import librosa
import numpy as np
import soundfile as sf

from config import TIMES

MEL_SETTINGS = dict(n_mels=40, fmin=30)
FFT_AT_44100 = 2048
HOP_AT_44100 = 512
MAX_MEL_HZ = 11025
POWER_FLOOR = 1e-8


class AudioExcluded(ValueError):
    """A WAV could not supply the required audio horizon."""


@lru_cache(maxsize=16)
def mel_bank(sample_rate, n_fft):
    return librosa.filters.mel(
        sr=sample_rate, n_fft=n_fft, fmax=min(MAX_MEL_HZ, sample_rate / 2), **MEL_SETTINGS,
    )


def logmel_prefixes(waveform, sample_rate, ends):
    n_fft = max(2, round(FFT_AT_44100 * sample_rate / 44100))
    hop = max(1, round(HOP_AT_44100 * sample_rate / 44100))
    frame_counts = (ends - n_fft) // hop + 1
    if np.any(frame_counts <= 0):
        raise ValueError("The earliest prefix cannot fit a complete analysis window")
    spectrum = librosa.stft(waveform[:ends[-1]], n_fft=n_fft, hop_length=hop, center=False)
    power = np.abs(spectrum) ** 2
    log_mel = np.log(np.maximum(mel_bank(sample_rate, n_fft) @ power, POWER_FLOOR))
    return np.stack([
        np.concatenate([log_mel[:, :n].mean(axis=1), log_mel[:, :n].std(axis=1)])
        for n in frame_counts
    ]).astype(np.float32, copy=False)


def prefix_features(path, times=TIMES, encoder=None):
    try:
        with sf.SoundFile(path) as audio:
            sample_rate = audio.samplerate
            ends = np.array([round(float(t) * sample_rate) for t in times])
            if audio.frames < ends[-1]:
                raise AudioExcluded("too_short")
            waveform = audio.read(int(ends[-1]), dtype="float32", always_2d=True)
    except (OSError, RuntimeError) as error:
        raise AudioExcluded("unreadable") from error
    if len(waveform) < ends[-1]:
        raise AudioExcluded("too_short")
    if not np.isfinite(waveform).all():
        raise AudioExcluded("unreadable")
    mono = waveform[:, 0] if waveform.shape[1] == 1 else waveform.mean(axis=1)
    if encoder is None:
        return logmel_prefixes(mono, sample_rate, ends), sample_rate
    vectors = np.stack([encoder(mono[:end].copy(), sample_rate) for end in ends])
    if vectors.ndim != 2 or vectors.shape[1] == 0 or not np.isfinite(vectors).all():
        raise ValueError("Encoder must return one finite feature vector per prefix")
    return vectors.astype(np.float32, copy=False), sample_rate


def timbre_adapter(checkpoint):
    import torch
    from timbre.export import encoder_from_checkpoint

    model = encoder_from_checkpoint(checkpoint, device="cpu").eval()
    required_rate = model.config["sample_rate"]
    kernel_size = 2 * model._frontend_padding + 1
    if round(TIMES[0] * required_rate) < kernel_size:
        raise ValueError("Timbre encoder requires more than 250 ms. Use the built-in log-mel extractor.")

    @torch.inference_mode()
    def encode_prefix(waveform, sample_rate):
        if sample_rate != required_rate:
            waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=required_rate)
        return model(torch.from_numpy(np.ascontiguousarray(waveform))[None])[0].numpy()

    return encode_prefix

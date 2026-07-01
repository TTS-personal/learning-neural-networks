"""
audio_processor.py
==================
Handles all audio I/O and feature extraction for the Yoruba TTS pipeline.

Pipeline:
  WAV file  →  load_wav()  →  compute_mel()  →  normalize_mel()
                                                       ↓
  synthesised mel  ←  mel_to_wav()  ←  Griffin-Lim vocoder

Mel-spectrogram parameters are chosen to balance speech quality and
training speed for the Common Voice Yoruba dataset (22 050 Hz mono).
"""

import numpy as np
import librosa
import soundfile as sf
from pathlib import Path

# ------------------------------------------------------------------ #
#  Global audio constants                                             #
# ------------------------------------------------------------------ #
SAMPLE_RATE   = 22050   # Hz — standard for TTS models
N_FFT         = 1024    # FFT window size in samples
HOP_LENGTH    = 256     # hop between frames in samples (~11.6 ms at 22 050 Hz)
WIN_LENGTH    = 1024    # analysis window length (same as N_FFT here)
N_MELS        = 80      # number of mel filter-bank bands
F_MIN         = 0.0     # lowest mel frequency (Hz)
F_MAX         = 8000.0  # highest mel frequency (Hz) — covers Yoruba tone range
PRE_EMPHASIS  = 0.97    # pre-emphasis filter coefficient
MEL_CLIP_MIN  = 1e-5    # minimum mel value before log (avoids log(0))
MEL_NORM_MIN  = -4.0    # normalised mel lower bound
MEL_NORM_MAX  =  4.0    # normalised mel upper bound
GRIFFIN_LIM_ITER = 60   # iterations for Griffin-Lim phase estimation


# ------------------------------------------------------------------ #
#  WAV I/O                                                            #
# ------------------------------------------------------------------ #

def load_wav(path: str | Path) -> np.ndarray:
    """
    Load a WAV file and return a float32 mono waveform resampled to
    SAMPLE_RATE.  Pre-emphasis is applied to boost high frequencies
    and improve mel-spectrogram quality.
    """
    wav, sr = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)

    # Pre-emphasis: y[n] = x[n] - alpha * x[n-1]
    wav = np.append(wav[0], wav[1:] - PRE_EMPHASIS * wav[:-1])

    # Normalise peak amplitude to [-1, 1]
    peak = np.max(np.abs(wav))
    if peak > 0:
        wav = wav / peak

    return wav.astype(np.float32)


def save_wav(wav: np.ndarray, path: str | Path, sample_rate: int = SAMPLE_RATE) -> None:
    """Write a float32 waveform to a WAV file using soundfile."""
    sf.write(str(path), wav, sample_rate)


# ------------------------------------------------------------------ #
#  Mel-spectrogram computation                                        #
# ------------------------------------------------------------------ #

def compute_mel(wav: np.ndarray) -> np.ndarray:
    """
    Compute an 80-band log-mel spectrogram.

    Returns:
        mel : float32 array of shape (N_MELS, T) where T is the number
              of time frames.  Values are in log scale, normalised to
              [MEL_NORM_MIN, MEL_NORM_MAX].
    """
    # Short-time Fourier transform magnitude
    stft = librosa.stft(
        wav,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window="hann",
        center=True,
    )
    magnitude = np.abs(stft)  # (1 + N_FFT//2, T)

    # Map to mel scale
    mel_basis = librosa.filters.mel(
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        n_mels=N_MELS,
        fmin=F_MIN,
        fmax=F_MAX,
    )
    mel = np.dot(mel_basis, magnitude)   # (N_MELS, T)

    # Log compression
    mel = np.log(np.clip(mel, a_min=MEL_CLIP_MIN, a_max=None))

    return normalize_mel(mel).astype(np.float32)


def normalize_mel(mel: np.ndarray) -> np.ndarray:
    """
    Linearly scale log-mel values into [MEL_NORM_MIN, MEL_NORM_MAX].
    This keeps the model's output in a bounded range compatible with
    ReLU / sigmoid activations.
    """
    # Empirical log-mel range before normalisation is roughly [-11.5, 2.0]
    log_min = -11.5
    log_max =  2.0
    mel_scaled = (mel - log_min) / (log_max - log_min)  # [0, 1]
    mel_scaled = mel_scaled * (MEL_NORM_MAX - MEL_NORM_MIN) + MEL_NORM_MIN
    return np.clip(mel_scaled, MEL_NORM_MIN, MEL_NORM_MAX)


def denormalize_mel(mel: np.ndarray) -> np.ndarray:
    """Inverse of normalize_mel — convert back to log-mel domain."""
    log_min = -11.5
    log_max =  2.0
    mel = (mel - MEL_NORM_MIN) / (MEL_NORM_MAX - MEL_NORM_MIN)
    return mel * (log_max - log_min) + log_min


# ------------------------------------------------------------------ #
#  Vocoder: Griffin-Lim algorithm                                     #
# ------------------------------------------------------------------ #

def mel_to_wav(mel: np.ndarray) -> np.ndarray:
    """
    Convert a normalised mel-spectrogram back to a waveform using the
    Griffin-Lim iterative phase reconstruction algorithm.

    Args:
        mel : float32 array (N_MELS, T), output of the model decoder.

    Returns:
        wav : float32 waveform at SAMPLE_RATE.
    """
    # Denormalise to log-mel
    mel_log = denormalize_mel(mel)

    # Invert log compression
    mel_linear = np.exp(mel_log)   # (N_MELS, T)

    # Invert mel filter-bank using pseudo-inverse
    mel_basis = librosa.filters.mel(
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        n_mels=N_MELS,
        fmin=F_MIN,
        fmax=F_MAX,
    )
    # Pseudo-inverse of mel_basis  →  (1+N_FFT//2, N_MELS)
    inv_mel_basis = np.linalg.pinv(mel_basis)
    stft_magnitude = np.maximum(0, np.dot(inv_mel_basis, mel_linear))  # (freq, T)

    # Griffin-Lim phase reconstruction
    wav = griffin_lim(stft_magnitude)

    # De-emphasise (inverse pre-emphasis)
    wav = de_emphasis(wav)

    return wav.astype(np.float32)


def griffin_lim(magnitude: np.ndarray) -> np.ndarray:
    """
    Estimate the waveform from a magnitude spectrogram using Griffin-Lim.

    Args:
        magnitude : (freq_bins, T) non-negative magnitude spectrogram.

    Returns:
        wav : reconstructed waveform.
    """
    # Initialise with random phase
    angles = np.exp(2j * np.pi * np.random.rand(*magnitude.shape))
    stft = magnitude * angles

    for _ in range(GRIFFIN_LIM_ITER):
        # ISTFT → time domain
        wav = librosa.istft(stft, hop_length=HOP_LENGTH, win_length=WIN_LENGTH)
        # Back to frequency domain — re-estimate phase
        stft = librosa.stft(wav, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH)
        # Keep target magnitude, update phase
        angles = np.exp(1j * np.angle(stft))
        stft = magnitude * angles

    return librosa.istft(stft, hop_length=HOP_LENGTH, win_length=WIN_LENGTH)


def de_emphasis(wav: np.ndarray, alpha: float = PRE_EMPHASIS) -> np.ndarray:
    """Inverse of pre-emphasis: y[n] = x[n] + alpha * y[n-1]."""
    result = np.zeros_like(wav)
    result[0] = wav[0]
    for i in range(1, len(wav)):
        result[i] = wav[i] + alpha * result[i - 1]
    return result


# ------------------------------------------------------------------ #
#  Utility: compute mel duration statistics for the dataset           #
# ------------------------------------------------------------------ #

def mel_frames(wav_len_samples: int) -> int:
    """Return the number of mel frames for a WAV of given length."""
    return 1 + (wav_len_samples - WIN_LENGTH) // HOP_LENGTH


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python audio_processor.py <path_to_wav>")
        sys.exit(1)
    wav_path = sys.argv[1]
    wav = load_wav(wav_path)
    mel = compute_mel(wav)
    print(f"WAV shape  : {wav.shape}  ({len(wav)/SAMPLE_RATE:.2f}s)")
    print(f"Mel shape  : {mel.shape}  (N_MELS={N_MELS}, T={mel.shape[1]})")
    print(f"Mel range  : [{mel.min():.3f}, {mel.max():.3f}]")
    recon = mel_to_wav(mel)
    out_path = "recon_test.wav"
    save_wav(recon, out_path)
    print(f"Reconstructed WAV saved to: {out_path}")

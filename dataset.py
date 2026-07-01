"""
dataset.py
==========
Loads the Yoruba TTS dataset, pairs each transcript with its mel-
spectrogram, and splits into train / validation sets.

Expected directory layout (relative to this file):
    MyTTSDataset/
        transcript.txt        -- pipe-delimited: filename.wav|text
        metadata.csv          -- pipe-delimited: id|text (no .wav suffix)
        wavs/
            common_voice_yo_*.wav

Usage:
    from dataset import YorubaTTSDataset, build_dataloaders
    train_set, val_set = build_dataloaders(data_dir="MyTTSDataset", val_ratio=0.1)
    for batch in train_set:
        mels, mel_lens, texts, text_lens, emotions, tones = batch
"""

import os
import random
import numpy as np # type: ignore
from pathlib import Path
from text_processor import text_to_sequence, get_tone_sequence, pad_sequences, PAD_IDX
from audio_processor import load_wav, compute_mel, N_MELS
from yoruba_dict import EMOTION_TO_IDX, DEFAULT_EMOTION

# Fix random seed for reproducible train/val split
_SPLIT_SEED = 42


# ------------------------------------------------------------------ #
#  Dataset class                                                      #
# ------------------------------------------------------------------ #

class YorubaTTSDataset:
    """
    Iterable dataset of (mel, text_sequence, emotion_id, tone_sequence) tuples.

    Items are loaded lazily from disk on first access so the dataset
    object is quick to construct regardless of dataset size.

    Args:
        pairs     : list of (wav_path, transcript_text) tuples
        max_mel_frames : clip mels longer than this (None = no clip)
    """

    def __init__(
        self,
        pairs: list[tuple[Path, str]],
        max_mel_frames: int | None = 800,
    ):
        self.pairs = pairs
        self.max_mel_frames = max_mel_frames

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        """
        Load and return a single sample as a dict with keys:
            mel       : float32 (N_MELS, T)
            text_seq  : list[int]
            emotion   : int
            tone_seq  : list[int]
            wav_path  : str (for debugging)
        """
        wav_path, text = self.pairs[idx]

        # --- Text processing ---
        text_seq, emotion_str = text_to_sequence(text)
        emotion_id = EMOTION_TO_IDX.get(f"<{emotion_str}>", EMOTION_TO_IDX[f"<{DEFAULT_EMOTION}>"])
        tone_seq = get_tone_sequence(text)

        # --- Audio processing ---
        wav = load_wav(wav_path)
        mel = compute_mel(wav)   # (N_MELS, T)

        # Clip overly long mel spectrograms to avoid OOM on GPU
        if self.max_mel_frames is not None and mel.shape[1] > self.max_mel_frames:
            mel = mel[:, : self.max_mel_frames]

        return {
            "mel":      mel,
            "text_seq": text_seq,
            "emotion":  emotion_id,
            "tone_seq": tone_seq,
            "wav_path": str(wav_path),
        }


# ------------------------------------------------------------------ #
#  Batch collation                                                     #
# ------------------------------------------------------------------ #

def collate_fn(samples: list[dict]) -> tuple:
    """
    Pad a list of samples to the same length and stack into arrays.

    Returns:
        mels       : float32 (B, N_MELS, T_max) — mel spectrograms
        mel_lens   : int32   (B,)                — true mel lengths
        texts      : int32   (B, L_max)          — padded text indices
        text_lens  : int32   (B,)                — true text lengths
        emotions   : int32   (B,)                — emotion IDs
        tones      : int32   (B, L_max)          — padded tone IDs
        gate_targets: float32 (B, T_max)         — 1 at last frame, 0 elsewhere
    """
    # Sort by mel length descending (helps with attention alignment)
    samples = sorted(samples, key=lambda s: s["mel"].shape[1], reverse=True)

    # --- Mel spectrograms ---
    mel_lens = [s["mel"].shape[1] for s in samples]
    T_max = max(mel_lens)
    B = len(samples)
    mels = np.zeros((B, N_MELS, T_max), dtype=np.float32)
    for i, s in enumerate(samples):
        t = s["mel"].shape[1]
        mels[i, :, :t] = s["mel"]

    # Stop-token gate target: 1.0 at the final mel frame, 0 elsewhere
    gate_targets = np.zeros((B, T_max), dtype=np.float32)
    for i, t in enumerate(mel_lens):
        gate_targets[i, t - 1] = 1.0

    # --- Text sequences ---
    text_seqs = [s["text_seq"] for s in samples]
    padded_texts, text_lens = pad_sequences(text_seqs, pad_value=PAD_IDX)

    # --- Tone sequences ---
    tone_seqs = [s["tone_seq"] for s in samples]
    padded_tones, _ = pad_sequences(tone_seqs, pad_value=0)

    # --- Emotions ---
    emotions = np.array([s["emotion"] for s in samples], dtype=np.int32)

    return (
        mels,
        np.array(mel_lens,   dtype=np.int32),
        np.array(padded_texts, dtype=np.int32),
        np.array(text_lens,  dtype=np.int32),
        emotions,
        np.array(padded_tones, dtype=np.int32),
        gate_targets,
    )


# ------------------------------------------------------------------ #
#  Simple DataLoader (pure Python, no torch)                         #
# ------------------------------------------------------------------ #

class DataLoader:
    """
    Minimal DataLoader that yields collated batches from a YorubaTTSDataset.
    Shuffles indices each epoch when shuffle=True.
    """

    def __init__(
        self,
        dataset: YorubaTTSDataset,
        batch_size: int = 8,
        shuffle: bool = True,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self) -> int:
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            random.shuffle(indices)

        for start in range(0, len(indices), self.batch_size):
            batch_idx = indices[start: start + self.batch_size]
            samples = [self.dataset[i] for i in batch_idx]
            yield collate_fn(samples)


# ------------------------------------------------------------------ #
#  Dataset builder                                                    #
# ------------------------------------------------------------------ #

def _load_transcript(data_dir: Path) -> list[tuple[Path, str]]:
    """
    Parse transcript.txt (pipe-delimited: filename.wav|text) and return
    a list of (wav_path, text) pairs that exist on disk.
    """
    transcript_path = data_dir / "transcript.txt"
    wav_dir = data_dir / "wavs"
    pairs = []
    missing = 0

    with open(transcript_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("|", maxsplit=1)
            if len(parts) != 2:
                continue
            filename, text = parts[0].strip(), parts[1].strip()
            wav_path = wav_dir / filename
            if wav_path.exists():
                pairs.append((wav_path, text))
            else:
                missing += 1

    if missing:
        print(f"[dataset] WARNING: {missing} transcript entries have no matching WAV file.")

    return pairs


def build_dataloaders(
    data_dir: str = "MyTTSDataset",
    val_ratio: float = 0.1,
    batch_size: int = 8,
    max_mel_frames: int = 800,
) -> tuple[DataLoader, DataLoader]:
    """
    Build train and validation DataLoaders from the Yoruba dataset.

    Args:
        data_dir      : path to the dataset root (contains transcript.txt, wavs/)
        val_ratio     : fraction of data used for validation (default 10 %)
        batch_size    : samples per batch
        max_mel_frames: clip mels longer than this to avoid GPU OOM

    Returns:
        (train_loader, val_loader)
    """
    data_path = Path(data_dir)
    all_pairs = _load_transcript(data_path)

    # Reproducible shuffle before splitting
    rng = random.Random(_SPLIT_SEED)
    rng.shuffle(all_pairs)

    n_val = max(1, int(len(all_pairs) * val_ratio))
    val_pairs   = all_pairs[:n_val]
    train_pairs = all_pairs[n_val:]

    print(f"[dataset] Total samples  : {len(all_pairs)}")
    print(f"[dataset] Training       : {len(train_pairs)}")
    print(f"[dataset] Validation     : {len(val_pairs)}")

    train_set = YorubaTTSDataset(train_pairs, max_mel_frames=max_mel_frames)
    val_set   = YorubaTTSDataset(val_pairs,   max_mel_frames=max_mel_frames)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


if __name__ == "__main__":
    # Quick sanity check — load one batch and print shapes
    train_loader, val_loader = build_dataloaders(
        data_dir="MyTTSDataset",
        val_ratio=0.1,
        batch_size=4,
    )
    batch = next(iter(train_loader))
    mels, mel_lens, texts, text_lens, emotions, tones, gates = batch
    print("\n[dataset] Sample batch shapes:")
    print(f"  mels        : {mels.shape}")
    print(f"  mel_lens    : {mel_lens}")
    print(f"  texts       : {texts.shape}")
    print(f"  text_lens   : {text_lens}")
    print(f"  emotions    : {emotions}")
    print(f"  tones       : {tones.shape}")
    print(f"  gate_targets: {gates.shape}")

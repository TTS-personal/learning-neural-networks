"""
test.py
=======
Evaluation script for the Yoruba TTS model.

What this does
--------------
1.  Loads the best checkpoint from the checkpoints/ directory.
2.  Picks 5 held-out validation samples.
3.  Synthesises speech for each sample's transcript.
4.  Computes MCD (Mel Cepstral Distortion) between the synthesised mel
    and the ground-truth mel from the original WAV.
5.  Saves synthesised WAV files to test_outputs/.
6.  Prints a summary table of per-sample MCD and mean MCD.
7.  Saves an alignment plot (attention heatmap) for each sample.

MCD lower is better; typical values for trained Tacotron-2 models are
in the range 6–9 dB.

Usage
-----
    python test.py
    python test.py --checkpoint checkpoints/checkpoint_best.npz --n_samples 10
"""

import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

from synthesizer import Synthesizer
from dataset import build_dataloaders, YorubaTTSDataset
from audio_processor import load_wav, compute_mel, mel_to_wav, save_wav, N_MELS, SAMPLE_RATE
from text_processor import sequence_to_text
from yoruba_dict import IDX_TO_EMOTION


# ------------------------------------------------------------------ #
#  Mel Cepstral Distortion (MCD)                                      #
# ------------------------------------------------------------------ #

def mel_cepstral_distortion(mel_synth: np.ndarray, mel_ref: np.ndarray) -> float:
    """
    Compute MCD-13 between two mel spectrograms.

    Both inputs: float32 (N_MELS, T).  The spectrograms are aligned to
    the shorter length before comparison.

    MCD = (10 / ln(10)) * sqrt(2 * sum((c1_i - c2_i)^2))
    where c1, c2 are the first 13 mel cepstral coefficients.

    Returns:
        mcd : float in dB (lower is better)
    """
    from scipy.fftpack import dct

    # Align lengths
    T = min(mel_synth.shape[1], mel_ref.shape[1])
    ms = mel_synth[:, :T]   # (N_MELS, T)
    mr = mel_ref[:,   :T]

    # Compute MFCCs from mel via DCT (first 13 coefficients)
    # DCT-II along the frequency axis (axis=0)
    c_synth = dct(ms, type=2, axis=0, norm="ortho")[:13, :]   # (13, T)
    c_ref   = dct(mr, type=2, axis=0, norm="ortho")[:13, :]

    # Per-frame MCD
    diff      = c_synth - c_ref                                  # (13, T)
    frame_mcd = np.sqrt(2.0 * np.sum(diff ** 2, axis=0))        # (T,)
    mcd       = (10.0 / np.log(10.0)) * frame_mcd.mean()

    return float(mcd)


# ------------------------------------------------------------------ #
#  Attention alignment plot                                           #
# ------------------------------------------------------------------ #

def save_alignment_plot(attn_hist: np.ndarray, output_path: str, title: str = ""):
    """
    Save a heatmap of the attention alignment matrix.

    attn_hist : (T_decoder, L_encoder) numpy array
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    img = ax.imshow(
        attn_hist.T,       # (L, T) — encoder on y-axis, decoder on x-axis
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        cmap="viridis",
    )
    plt.colorbar(img, ax=ax, label="Attention weight")
    ax.set_xlabel("Decoder step (time)")
    ax.set_ylabel("Encoder position (character)")
    if title:
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()


# ------------------------------------------------------------------ #
#  Main test function                                                 #
# ------------------------------------------------------------------ #

def test(args):
    os.makedirs(args.output_dir, exist_ok=True)
    print("\n" + "=" * 60)
    print("  Yoruba TTS — Evaluation")
    print(f"  Checkpoint : {args.checkpoint}")
    print(f"  Samples    : {args.n_samples}")
    print(f"  Output dir : {args.output_dir}")
    print("=" * 60 + "\n")

    # Load synthesiser
    synth = Synthesizer(
        checkpoint_path=args.checkpoint,
        max_frames=args.max_frames,
        gate_threshold=args.gate_threshold,
    )

    # Load validation set (same split used during training)
    _, val_loader = build_dataloaders(
        data_dir=args.data_dir,
        val_ratio=0.1,
        batch_size=1,     # one sample at a time for evaluation
        max_mel_frames=None,
    )

    # Collect up to n_samples from the validation set
    val_samples = []
    for batch in val_loader:
        mels, mel_lens, texts, text_lens, emotions, tones, gates = batch
        val_samples.append({
            "mel":        mels[0],         # (N_MELS, T)
            "mel_len":    int(mel_lens[0]),
            "text_seq":   texts[0].tolist(),
            "emotion_id": int(emotions[0]),
        })
        if len(val_samples) >= args.n_samples:
            break

    if not val_samples:
        print("[test] ERROR: Validation set is empty.")
        return

    # ----------------------------------------------------------------
    #  Evaluate each sample
    # ----------------------------------------------------------------
    results = []

    for idx, sample in enumerate(tqdm(val_samples, desc="Evaluating")):
        # Recover text from index sequence
        text = sequence_to_text(sample["text_seq"])
        emotion_tag = IDX_TO_EMOTION.get(sample["emotion_id"], "<neutral>")
        emotion_name = emotion_tag.strip("<>")

        if not text.strip():
            print(f"[test] Sample {idx}: empty text, skipping.")
            continue

        # Synthesise
        try:
            import torch
            char_arr, tone_arr, emo_arr = synth._prepare_input(text, emotion_name)
            with torch.no_grad():
                mel_postnet_dev, attn_dev = synth.model.infer(
                    char_arr, tone_arr, emo_arr, max_frames=args.max_frames
                )
            mel_synth = mel_postnet_dev[0].cpu().numpy()   # (N_MELS, T_synth)
            attn_np   = attn_dev[0].cpu().numpy()           # (T_synth, L)
        except Exception as e:
            print(f"[test] Sample {idx}: synthesis failed — {e}")
            continue

        # Ground-truth mel (from batch, already normalised)
        mel_ref = sample["mel"][:, :sample["mel_len"]]   # (N_MELS, T_ref)

        # MCD
        mcd = mel_cepstral_distortion(mel_synth, mel_ref)

        # Save synthesised WAV
        wav = mel_to_wav(mel_synth)
        wav_path = os.path.join(args.output_dir, f"sample_{idx:02d}.wav")
        save_wav(wav, wav_path)

        # Save ground-truth WAV (for listening comparison)
        ref_wav = mel_to_wav(mel_ref)
        ref_path = os.path.join(args.output_dir, f"sample_{idx:02d}_ref.wav")
        save_wav(ref_wav, ref_path)

        # Attention alignment plot
        attn_path = os.path.join(args.output_dir, f"sample_{idx:02d}_attn.png")
        save_alignment_plot(attn_np, attn_path, title=f"Sample {idx}: {text[:40]}")

        results.append({
            "idx":     idx,
            "text":    text,
            "emotion": emotion_name,
            "mcd":     mcd,
            "wav":     wav_path,
        })

        tqdm.write(f"  [{idx:02d}] MCD={mcd:.2f} dB  | emotion={emotion_name}")
        tqdm.write(f"        text={text[:60]}{'...' if len(text)>60 else ''}")

    # ----------------------------------------------------------------
    #  Summary
    # ----------------------------------------------------------------
    if not results:
        print("[test] No results produced.")
        return

    mcd_values = [r["mcd"] for r in results]
    mean_mcd   = float(np.mean(mcd_values))
    std_mcd    = float(np.std(mcd_values))

    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)
    print(f"  {'Sample':<8} {'MCD (dB)':<12} {'Emotion':<12} {'Text'}")
    print(f"  {'-'*8} {'-'*12} {'-'*12} {'-'*30}")
    for r in results:
        print(f"  {r['idx']:<8} {r['mcd']:<12.2f} {r['emotion']:<12} {r['text'][:40]}")
    print(f"\n  Mean MCD : {mean_mcd:.2f} dB  ±  {std_mcd:.2f} dB")
    print(f"  (Lower is better; trained Tacotron-2 ~6–9 dB)")
    print(f"\n  Output files saved to: {args.output_dir}/")
    print("=" * 60)


# ------------------------------------------------------------------ #
#  CLI entry point                                                    #
# ------------------------------------------------------------------ #

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate Yoruba TTS model")
    p.add_argument(
        "--checkpoint",
        default="checkpoints/checkpoint_best.npz",
        help="Path to trained model checkpoint",
    )
    p.add_argument(
        "--data_dir",
        default="MyTTSDataset",
        help="Dataset directory",
    )
    p.add_argument(
        "--output_dir",
        default="test_outputs",
        help="Directory to save synthesised WAV files and plots",
    )
    p.add_argument(
        "--n_samples",
        type=int,
        default=5,
        help="Number of validation samples to evaluate",
    )
    p.add_argument(
        "--max_frames",
        type=int,
        default=1000,
        help="Maximum decoder steps during synthesis",
    )
    p.add_argument(
        "--gate_threshold",
        type=float,
        default=0.5,
        help="Stop-gate probability threshold",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    test(args)

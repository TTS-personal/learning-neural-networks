"""
synthesizer.py
==============
Inference-only module: convert Yoruba text → mel spectrogram → WAV.

Pipeline
--------
  text string
      │
      ▼  text_processor.text_to_sequence()
  int sequence + emotion id + tone sequence
      │
      ▼  YorubaTTS.infer()  (Encoder + Decoder + PostNet)
  mel spectrogram  (1, N_MELS, T)
      │
      ▼  Griffin-Lim vocoder
  waveform  (T_samples,)  →  saved as .wav

Usage (script)
--------------
    python synthesizer.py --text "Ẹ káàbọ̀" \\
        --checkpoint checkpoints/checkpoint_best.pt \\
        --emotion neutral \\
        --output output.wav

Usage (API)
-----------
    from synthesizer import Synthesizer
    synth = Synthesizer("checkpoints/checkpoint_best.pt")
    wav = synth.synthesize("Ẹ káàbọ̀", emotion="happy")
    synth.save_wav(wav, "output.wav")
"""

import argparse
import numpy as np
import torch
from pathlib import Path

from model import YorubaTTS
from text_processor import text_to_sequence, get_tone_sequence
from audio_processor import mel_to_wav, save_wav, SAMPLE_RATE
from yoruba_dict import EMOTION_TO_IDX, DEFAULT_EMOTION, EMOTION_TAGS


class Synthesizer:
    """
    Load a trained YorubaTTS checkpoint and synthesise speech from text.

    Args:
        checkpoint_path : path to .pt checkpoint file
        max_frames      : maximum decoder steps (prevents infinite loops)
        gate_threshold  : stop-token probability threshold (0.5 is typical)
    """

    def __init__(
        self,
        checkpoint_path: str,
        max_frames: int = 1000,
        gate_threshold: float = 0.5,
    ):
        self.max_frames     = max_frames
        self.gate_threshold = gate_threshold
        self.device         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = YorubaTTS()
        self.model.load(checkpoint_path, device=str(self.device))
        self.model.to(self.device)
        self.model.eval()
        print(f"[synthesizer] Model loaded from {checkpoint_path}  (device={self.device})")

    def _prepare_input(self, text: str, emotion: str):
        """Convert text + emotion label into device tensors."""
        text_seq, detected_emotion = text_to_sequence(text)
        tone_seq = get_tone_sequence(text)

        emotion_name = emotion.lower().strip("<>") if emotion else detected_emotion
        emotion_key  = f"<{emotion_name}>"
        if emotion_key not in EMOTION_TO_IDX:
            print(f"[synthesizer] Unknown emotion '{emotion_name}', using '{DEFAULT_EMOTION}'")
            emotion_key = f"<{DEFAULT_EMOTION}>"
        emotion_id = EMOTION_TO_IDX[emotion_key]

        char_t = torch.tensor([text_seq],  dtype=torch.long).to(self.device)
        tone_t = torch.tensor([tone_seq],  dtype=torch.long).to(self.device)
        emo_t  = torch.tensor([emotion_id], dtype=torch.long).to(self.device)
        return char_t, tone_t, emo_t

    def synthesize(self, text: str, emotion: str = "neutral") -> np.ndarray:
        """
        Synthesise speech for the given Yoruba text.

        Returns:
            wav : float32 numpy waveform at SAMPLE_RATE
        """
        if not text.strip():
            raise ValueError("Input text is empty.")

        char_idx, tone_idx, emotion_id = self._prepare_input(text, emotion)

        with torch.no_grad():
            mel_postnet, _ = self.model.infer(
                char_idx, tone_idx, emotion_id,
                max_frames=self.max_frames,
                gate_threshold=self.gate_threshold,
            )

        mel_np = mel_postnet[0].cpu().numpy()   # (N_MELS, T)
        return mel_to_wav(mel_np).astype(np.float32)

    @staticmethod
    def save_wav(wav: np.ndarray, path: str, sample_rate: int = SAMPLE_RATE) -> None:
        save_wav(wav, path, sample_rate)
        print(f"[synthesizer] Saved WAV → {path}")

    def synthesize_and_save(self, text: str, output_path: str, emotion: str = "neutral"):
        wav = self.synthesize(text, emotion)
        self.save_wav(wav, output_path)
        return wav


# ------------------------------------------------------------------ #
#  CLI entry point                                                    #
# ------------------------------------------------------------------ #

def parse_args():
    p = argparse.ArgumentParser(description="Synthesise Yoruba speech from text")
    p.add_argument("--text", required=True)
    p.add_argument("--checkpoint", default="checkpoints/checkpoint_best.pt")
    p.add_argument("--emotion", default="neutral",
                   choices=[e.strip("<>") for e in EMOTION_TAGS])
    p.add_argument("--output", default="output.wav")
    p.add_argument("--max_frames", type=int, default=1000)
    p.add_argument("--gate_threshold", type=float, default=0.5)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    synth = Synthesizer(
        checkpoint_path=args.checkpoint,
        max_frames=args.max_frames,
        gate_threshold=args.gate_threshold,
    )
    print(f"\nSynthesising: \"{args.text}\"")
    wav = synth.synthesize(args.text, emotion=args.emotion)
    synth.save_wav(wav, args.output)
    print(f"Duration    : {len(wav)/SAMPLE_RATE:.2f}s  |  Output: {args.output}")

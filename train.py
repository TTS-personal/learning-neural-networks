"""
train.py
========
PyTorch training loop for the Yoruba TTS model.

What this does
--------------
1.  Builds the YorubaTTS model and moves it to GPU (if available) or CPU.
2.  Loads the dataset and creates train / validation DataLoaders.
3.  Trains for --epochs epochs with:
      - Teacher-forced forward pass
      - MSE mel loss (decoder + postnet) + BCE gate loss + attention entropy
      - Adam optimiser with cosine LR annealing
      - Global gradient norm clipping
4.  Saves checkpoints every --save_every epochs and on best validation loss.
5.  Plots training curves to training_loss.png.

Usage
-----
    python train.py
    python train.py --epochs 300 --batch_size 8
    python train.py --resume --checkpoint_dir checkpoints
"""

import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import YorubaTTS
from dataset import build_dataloaders


# ------------------------------------------------------------------ #
#  Argument parsing                                                   #
# ------------------------------------------------------------------ #

def parse_args():
    p = argparse.ArgumentParser(description="Train Yoruba TTS (PyTorch)")
    p.add_argument("--data_dir",        default="MyTTSDataset")
    p.add_argument("--checkpoint_dir",  default="checkpoints")
    p.add_argument("--epochs",          type=int,   default=300)
    p.add_argument("--batch_size",      type=int,   default=8)
    p.add_argument("--lr",              type=float, default=1e-3)
    p.add_argument("--weight_decay",    type=float, default=1e-6)
    p.add_argument("--clip_norm",       type=float, default=1.0)
    p.add_argument("--val_ratio",       type=float, default=0.1)
    p.add_argument("--save_every",      type=int,   default=10)
    p.add_argument("--max_mel_frames",  type=int,   default=800)
    p.add_argument("--mel_loss_weight",     type=float, default=1.0)
    p.add_argument("--postnet_loss_weight", type=float, default=1.0)
    p.add_argument("--gate_loss_weight",    type=float, default=1.0)
    p.add_argument("--attn_loss_weight",    type=float, default=1e-3)
    p.add_argument("--resume", action="store_true",
                   help="Resume from latest checkpoint in checkpoint_dir")
    return p.parse_args()


# ------------------------------------------------------------------ #
#  Loss functions                                                     #
# ------------------------------------------------------------------ #

def batch_to_tensors(batch, device):
    """Convert a batch of numpy arrays from the custom DataLoader to tensors."""
    mels, mel_lens, texts, text_lens, emotions, tones, gate_targets = batch
    return (
        torch.tensor(mels,         dtype=torch.float32).to(device),
        torch.tensor(mel_lens,     dtype=torch.long).to(device),
        torch.tensor(texts,        dtype=torch.long).to(device),
        torch.tensor(text_lens,    dtype=torch.long).to(device),
        torch.tensor(emotions,     dtype=torch.long).to(device),
        torch.tensor(tones,        dtype=torch.long).to(device),
        torch.tensor(gate_targets, dtype=torch.float32).to(device),
    )


def make_mel_mask(mel_lens: torch.Tensor, max_T: int) -> torch.Tensor:
    """
    Build a (B, T) float mask: 1.0 for valid frames, 0.0 for padding.
    """
    B = mel_lens.shape[0]
    mask = torch.arange(max_T, device=mel_lens.device).unsqueeze(0) < mel_lens.unsqueeze(1)
    return mask.float()   # (B, T)


def compute_losses(
    mel_dec:      torch.Tensor,   # (B, N_MELS, T)
    mel_post:     torch.Tensor,   # (B, N_MELS, T)
    gate_logits:  torch.Tensor,   # (B, T)
    attn_hist:    torch.Tensor,   # (B, T, L)
    mel_targets:  torch.Tensor,   # (B, N_MELS, T)
    gate_targets: torch.Tensor,   # (B, T)
    mel_lens:     torch.Tensor,   # (B,)
    args,
) -> tuple[torch.Tensor, dict]:
    """
    Compute total loss and return a dict of individual components.

    Components
    ----------
    mel_loss     : masked MSE on decoder mel output
    postnet_loss : masked MSE on postnet-refined mel output
    gate_loss    : masked BCE (logits) on stop-token gate
    attn_loss    : attention entropy regularisation (lower = more focused)
    """
    mask = make_mel_mask(mel_lens, mel_targets.shape[2])   # (B, T)

    # Expand mask over mel channels: (B, 1, T) → broadcasts to (B, N_MELS, T)
    mel_mask = mask.unsqueeze(1)

    # MSE mel losses (mean over valid positions only)
    n_valid = mel_mask.sum().clamp(min=1)
    mel_loss     = ((mel_dec  - mel_targets) ** 2 * mel_mask).sum() / n_valid
    postnet_loss = ((mel_post - mel_targets) ** 2 * mel_mask).sum() / n_valid

    # BCE gate loss (numerically stable via logits)
    gate_loss = F.binary_cross_entropy_with_logits(
        gate_logits * mask,
        gate_targets * mask,
        reduction="sum",
    ) / mask.sum().clamp(min=1)

    # Attention entropy regularisation — penalise diffuse distributions
    attn_entropy = -(attn_hist * (attn_hist + 1e-9).log()).sum(dim=-1)  # (B, T)
    attn_loss    = (attn_entropy * mask).sum() / mask.sum().clamp(min=1)

    total = (
        args.mel_loss_weight     * mel_loss
        + args.postnet_loss_weight * postnet_loss
        + args.gate_loss_weight    * gate_loss
        + args.attn_loss_weight    * attn_loss
    )

    loss_dict = {
        "mel":     mel_loss.item(),
        "postnet": postnet_loss.item(),
        "gate":    gate_loss.item(),
        "attn":    attn_loss.item(),
        "total":   total.item(),
    }
    return total, loss_dict


# ------------------------------------------------------------------ #
#  Checkpoint helpers                                                 #
# ------------------------------------------------------------------ #

def save_checkpoint(model, optimizer, scheduler, epoch, val_loss, args, tag: str):
    """Save model weights + optimiser state to checkpoint_dir/tag.pt."""
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    pt_path  = os.path.join(args.checkpoint_dir, f"checkpoint_{tag}.pt")
    opt_path = os.path.join(args.checkpoint_dir, f"checkpoint_{tag}_opt.json")

    torch.save(model.state_dict(), pt_path)

    meta = {
        "epoch":     epoch,
        "val_loss":  val_loss,
        "lr":        scheduler.get_last_lr()[0] if hasattr(scheduler, "get_last_lr") else args.lr,
    }
    with open(opt_path, "w") as f:
        json.dump(meta, f, indent=2)

    # Also save full training state for --resume
    state_path = os.path.join(args.checkpoint_dir, f"checkpoint_{tag}_state.pt")
    torch.save({
        "epoch":          epoch,
        "model_state":    model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "val_loss":       val_loss,
    }, state_path)


def load_checkpoint(model, optimizer, scheduler, args):
    """Load latest checkpoint for --resume. Returns start epoch."""
    state_path = os.path.join(args.checkpoint_dir, "checkpoint_latest_state.pt")
    if not os.path.exists(state_path):
        print("[train] No checkpoint found — starting from scratch.")
        return 0, float("inf")

    state = torch.load(state_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state"])
    optimizer.load_state_dict(state["optimizer_state"])
    scheduler.load_state_dict(state["scheduler_state"])
    start_epoch = state["epoch"] + 1
    best_loss   = state.get("val_loss", float("inf"))
    print(f"[train] Resumed from epoch {state['epoch']}  (val_loss={best_loss:.4f})")
    return start_epoch, best_loss


# ------------------------------------------------------------------ #
#  Validation                                                         #
# ------------------------------------------------------------------ #

def validate(model, val_loader, device, args) -> dict:
    """Run one pass over the validation set. Returns mean loss dict."""
    model.eval()
    totals = {"mel": 0, "postnet": 0, "gate": 0, "attn": 0, "total": 0}
    n_batches = 0

    with torch.no_grad():
        for batch in val_loader:
            mels, mel_lens, texts, text_lens, emotions, tones, gate_targets = \
                batch_to_tensors(batch, device)

            mel_dec, mel_post, gate_logits, attn_hist = model(
                texts, tones, emotions, mels, mel_lens
            )
            _, loss_dict = compute_losses(
                mel_dec, mel_post, gate_logits, attn_hist,
                mels, gate_targets, mel_lens, args,
            )
            for k in totals:
                totals[k] += loss_dict[k]
            n_batches += 1

    model.train()
    return {k: v / max(n_batches, 1) for k, v in totals.items()}


# ------------------------------------------------------------------ #
#  Loss curve plot                                                    #
# ------------------------------------------------------------------ #

def plot_losses(history: dict, output_path: str = "training_loss.png"):
    """Save a 2×2 subplot of all four loss components over epochs."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Yoruba TTS — Training Curves", fontsize=14)

    keys   = ["total", "mel", "gate", "attn"]
    titles = ["Total Loss", "Mel MSE Loss", "Gate BCE Loss", "Attention Entropy"]

    for ax, key, title in zip(axes.flat, keys, titles):
        if f"train_{key}" in history:
            ax.plot(history[f"train_{key}"], label="train")
        if f"val_{key}" in history:
            ax.plot(history[f"val_{key}"],   label="val", linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
    print(f"[train] Loss curves saved → {output_path}")


# ------------------------------------------------------------------ #
#  Main training loop                                                 #
# ------------------------------------------------------------------ #

def train(args):
    # ---- Device setup ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n" + "=" * 60)
    print("  Yoruba TTS — Training  (PyTorch)")
    print(f"  Device  : {device}")
    print(f"  Epochs  : {args.epochs}")
    print(f"  Batch   : {args.batch_size}")
    print(f"  LR      : {args.lr}")
    print("=" * 60 + "\n")

    # ---- Data ----
    train_loader, val_loader = build_dataloaders(
        data_dir=args.data_dir,
        val_ratio=args.val_ratio,
        batch_size=args.batch_size,
        max_mel_frames=args.max_mel_frames,
    )

    # ---- Model ----
    model = YorubaTTS().to(device)
    print(f"[train] Parameters: {model.num_parameters():,}")

    # ---- Optimiser & scheduler ----
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-5,
    )

    # ---- Resume ----
    start_epoch = 0
    best_val_loss = float("inf")
    if args.resume:
        start_epoch, best_val_loss = load_checkpoint(model, optimizer, scheduler, args)

    # ---- History for plotting ----
    history = {k: [] for k in
               ["train_total", "train_mel", "train_gate", "train_attn",
                "val_total",   "val_mel",   "val_gate",   "val_attn"]}

    # ---- Training ----
    model.train()
    epoch_bar = tqdm(range(start_epoch, args.epochs), desc="Epochs", unit="ep", position=0)

    for epoch in epoch_bar:
        train_totals = {"mel": 0, "postnet": 0, "gate": 0, "attn": 0, "total": 0}
        n_batches = 0

        batch_bar = tqdm(
            train_loader,
            desc=f"  Ep {epoch+1:04d}",
            unit="batch",
            position=1,
            leave=False,
        )

        for batch in batch_bar:
            mels, mel_lens, texts, text_lens, emotions, tones, gate_targets = \
                batch_to_tensors(batch, device)

            # Forward pass
            mel_dec, mel_post, gate_logits, attn_hist = model(
                texts, tones, emotions, mels, mel_lens
            )

            # Loss
            total_loss, loss_dict = compute_losses(
                mel_dec, mel_post, gate_logits, attn_hist,
                mels, gate_targets, mel_lens, args,
            )

            # Backward + optimiser step
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
            optimizer.step()

            # Accumulate for epoch average
            for k in train_totals:
                train_totals[k] += loss_dict[k]
            n_batches += 1

            batch_bar.set_postfix(
                loss=f"{loss_dict['total']:.3f}",
                mel=f"{loss_dict['mel']:.3f}",
            )

        scheduler.step()

        # ---- Epoch averages ----
        train_mean = {k: v / max(n_batches, 1) for k, v in train_totals.items()}

        # ---- Validation ----
        val_mean = validate(model, val_loader, device, args)

        # ---- History ----
        for k in ["total", "mel", "gate", "attn"]:
            history[f"train_{k}"].append(train_mean[k])
            history[f"val_{k}"].append(val_mean[k])

        epoch_bar.set_postfix(
            tr=f"{train_mean['total']:.3f}",
            vl=f"{val_mean['total']:.3f}",
            lr=f"{scheduler.get_last_lr()[0]:.2e}",
        )

        # ---- Checkpointing ----
        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(model, optimizer, scheduler, epoch, val_mean["total"], args,
                            tag=f"epoch_{epoch+1:04d}")

        if val_mean["total"] < best_val_loss:
            best_val_loss = val_mean["total"]
            save_checkpoint(model, optimizer, scheduler, epoch, best_val_loss, args,
                            tag="best")
            tqdm.write(f"  [✓] New best val loss: {best_val_loss:.4f}  (epoch {epoch+1})")

        # Always save latest for --resume
        save_checkpoint(model, optimizer, scheduler, epoch, val_mean["total"], args,
                        tag="latest")

    # ---- Final plot ----
    plot_losses(history)
    print(f"\n[train] Training complete. Best val loss: {best_val_loss:.4f}")
    print(f"[train] Checkpoints saved to: {args.checkpoint_dir}/")


# ------------------------------------------------------------------ #
#  Entry point                                                        #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    args = parse_args()
    train(args)

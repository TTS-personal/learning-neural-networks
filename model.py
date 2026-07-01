"""
model.py
========
Yoruba TTS model implemented in PyTorch — Tacotron-2-style architecture.

Architecture overview
---------------------
  Text + Tones
      │
      ▼  Encoder
  Encoder output  (B, L, 1024)
      │
      ▼  LocationAttention (at each decoder step)
  Context vector  (B, 1024)
      │
      ▼  Decoder (teacher-forced training / autoregressive inference)
  Mel decoder     (B, N_MELS, T)
  Gate logits     (B, T)
  Attention hist  (B, T, L)
      │
      ▼  PostNet (residual refinement)
  Mel postnet     (B, N_MELS, T)

Model constants
---------------
  EMBED_DIM        = 768   character embedding width
  ENC_CONV_CH      = 768   encoder conv channels
  ENC_LSTM_HIDDEN  = 512   per-direction; bidir output = 1024
  ATTN_DIM         = 256   attention projection dimension
  ATTN_LOC_FILTERS = 32    location conv filters
  PRENET_DIM       = 512   pre-net hidden size
  DEC_LSTM_HIDDEN  = 1536  decoder LSTM hidden size
  DEC_LSTM_LAYERS  = 3     number of stacked decoder LSTMs
  POSTNET_CH       = 768   post-net conv channels
  POSTNET_LAYERS   = 7     post-net depth

Usage
-----
    from model import YorubaTTS
    model = YorubaTTS().to(device)
    mel_dec, mel_post, gate_logits, attn_hist = model(
        char_idx, tone_idx, emotion_ids, mel_targets, mel_lens
    )
"""

import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

from yoruba_dict import VOCAB_SIZE, NUM_TONES, NUM_EMOTIONS
from audio_processor import N_MELS

# ------------------------------------------------------------------ #
#  Model hyper-parameters                                             #
# ------------------------------------------------------------------ #

EMBED_DIM         = 768    # character embedding dimension
TONE_EMBED_DIM    = 128    # tone embedding dimension
EMOTION_EMBED_DIM = 128    # emotion embedding dimension
ENC_CONV_CH       = 768    # encoder conv channels
ENC_CONV_LAYERS   = 5      # encoder conv depth
ENC_LSTM_HIDDEN   = 512    # per direction; total encoder output = 1024
ENC_OUT_DIM       = ENC_LSTM_HIDDEN * 2   # 1024

ATTN_DIM          = 256    # attention projection size
ATTN_LOC_FILTERS  = 32     # location-sensitive conv filters
ATTN_LOC_KERNEL   = 31     # large kernel integrates alignment history

PRENET_DIM        = 512    # pre-net hidden width
PRENET_LAYERS     = 3      # number of pre-net linear layers
DEC_LSTM_HIDDEN   = 1536   # decoder LSTM hidden units per layer
DEC_LSTM_LAYERS   = 3      # stacked LSTM depth

POSTNET_CH        = 768    # post-net conv channels
POSTNET_LAYERS    = 7      # post-net depth


# ------------------------------------------------------------------ #
#  Weight initialisation helpers                                      #
# ------------------------------------------------------------------ #

def _init_linear(layer: nn.Linear) -> None:
    """Xavier uniform for linear weight; zero bias."""
    nn.init.xavier_uniform_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


def _init_conv(layer: nn.Conv1d) -> None:
    """Xavier uniform for conv weight; zero bias."""
    nn.init.xavier_uniform_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


def _init_lstm_cell(cell: nn.LSTMCell) -> None:
    """Orthogonal init for LSTM cell weights; forget-gate bias=1."""
    nn.init.orthogonal_(cell.weight_ih)
    nn.init.orthogonal_(cell.weight_hh)
    nn.init.zeros_(cell.bias_ih)
    nn.init.zeros_(cell.bias_hh)
    # Forget-gate bias = 1 helps gradient flow early in training
    H = cell.hidden_size
    cell.bias_ih.data[H:2*H].fill_(1.0)
    cell.bias_hh.data[H:2*H].fill_(1.0)


# ------------------------------------------------------------------ #
#  Encoder                                                            #
# ------------------------------------------------------------------ #

class Encoder(nn.Module):
    """
    Character + tone sequence → encoder output (B, L, 1024).

    Pipeline:
        char_embed(B,L,768) + tone_embed(B,L,128)
            → concat(B,L,896) → project(B,L,768) → ReLU
            → 5× Conv1d(768,768,k=5,pad=2) + BN + ReLU
            → BiLSTM(512 per dir) → (B, L, 1024)
    """

    def __init__(self):
        super().__init__()
        self.char_embed = nn.Embedding(VOCAB_SIZE, EMBED_DIM)
        self.tone_embed = nn.Embedding(NUM_TONES, TONE_EMBED_DIM)

        # Merge char+tone embeddings into the conv channel width
        self.input_proj = nn.Linear(EMBED_DIM + TONE_EMBED_DIM, ENC_CONV_CH)

        # 5 × (Conv1d + BatchNorm) blocks; ReLU applied in forward
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(ENC_CONV_CH, ENC_CONV_CH, kernel_size=5, padding=2),
                nn.BatchNorm1d(ENC_CONV_CH),
            )
            for _ in range(ENC_CONV_LAYERS)
        ])

        # BiLSTM: outputs (B, L, 2*ENC_LSTM_HIDDEN) = (B, L, 1024)
        self.lstm = nn.LSTM(
            ENC_CONV_CH,
            ENC_LSTM_HIDDEN,
            batch_first=True,
            bidirectional=True,
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.char_embed.weight, std=0.01)
        nn.init.normal_(self.tone_embed.weight, std=0.01)
        _init_linear(self.input_proj)
        for seq in self.convs:
            _init_conv(seq[0])
        for name, param in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            else:
                nn.init.zeros_(param)

    def forward(self, char_idx: torch.Tensor, tone_idx: torch.Tensor) -> torch.Tensor:
        """
        Args:
            char_idx : (B, L) int
            tone_idx : (B, L) int
        Returns:
            enc_out  : (B, L, 1024)
        """
        char_emb = self.char_embed(char_idx)           # (B, L, 768)
        tone_emb = self.tone_embed(tone_idx)           # (B, L, 128)
        x = torch.cat([char_emb, tone_emb], dim=-1)   # (B, L, 896)
        x = F.relu(self.input_proj(x))                # (B, L, 768)

        x = x.transpose(1, 2)                         # (B, 768, L) for Conv1d
        for conv_bn in self.convs:
            x = F.relu(conv_bn(x))
        x = x.transpose(1, 2)                         # (B, L, 768)

        enc_out, _ = self.lstm(x)                     # (B, L, 1024)
        return enc_out


# ------------------------------------------------------------------ #
#  Location-Sensitive Attention                                       #
# ------------------------------------------------------------------ #

class LocationAttention(nn.Module):
    """
    Attention with location features (Chorowski et al., 2015).

    At each decoder step:
        energy  = V · tanh(W_q·query + W_k·keys + W_loc·loc_feat)
        weights = softmax(energy)
        context = weights @ enc_out
    """

    def __init__(self):
        super().__init__()
        self.W_query  = nn.Linear(DEC_LSTM_HIDDEN, ATTN_DIM, bias=True)
        self.W_keys   = nn.Linear(ENC_OUT_DIM, ATTN_DIM, bias=False)
        self.loc_conv = nn.Conv1d(
            1, ATTN_LOC_FILTERS,
            kernel_size=ATTN_LOC_KERNEL,
            padding=ATTN_LOC_KERNEL // 2,
        )
        self.W_loc    = nn.Linear(ATTN_LOC_FILTERS, ATTN_DIM, bias=False)
        self.V        = nn.Linear(ATTN_DIM, 1, bias=False)

        for layer in [self.W_query, self.W_keys, self.W_loc, self.V]:
            _init_linear(layer)
        _init_conv(self.loc_conv)

    def forward(
        self,
        query:    torch.Tensor,   # (B, DEC_LSTM_HIDDEN)
        enc_keys: torch.Tensor,   # (B, L, ATTN_DIM)  — pre-projected
        enc_out:  torch.Tensor,   # (B, L, ENC_OUT_DIM)
        cum_attn: torch.Tensor,   # (B, L)
    ):
        """
        Returns:
            context : (B, ENC_OUT_DIM)
            weights : (B, L)
        """
        q   = self.W_query(query).unsqueeze(1)           # (B, 1, ATTN_DIM)
        loc = self.loc_conv(cum_attn.unsqueeze(1))        # (B, 32, L)
        loc = self.W_loc(loc.transpose(1, 2))             # (B, L, ATTN_DIM)
        energy  = self.V(torch.tanh(q + enc_keys + loc)).squeeze(-1)  # (B, L)
        weights = F.softmax(energy, dim=-1)               # (B, L)
        context = torch.bmm(weights.unsqueeze(1), enc_out).squeeze(1) # (B, 1024)
        return context, weights


# ------------------------------------------------------------------ #
#  Decoder                                                            #
# ------------------------------------------------------------------ #

class Decoder(nn.Module):
    """
    Autoregressive mel-spectrogram decoder with location-sensitive attention.

    Each step t:
        prenet_out        = PreNet(mel_{t-1})
        h[0], c[0]        = LSTMCell0( cat(prenet_out, context_{t-1}) )
        context_t, attn_t = Attention(h[0], enc_keys, cum_attn)
        h[1], c[1]        = LSTMCell1(h[0])
        h[2], c[2]        = LSTMCell2(h[1])
        proj_in           = cat(h[2], context_t)   # (B, 2560)
        mel_t             = ReLU( mel_proj(proj_in) )
        gate_t            = gate_proj(proj_in)       # raw logit
    """

    def __init__(self):
        super().__init__()

        # Emotion conditioning
        self.emotion_embed = nn.Embedding(NUM_EMOTIONS, EMOTION_EMBED_DIM)
        self.emotion_proj  = nn.Linear(EMOTION_EMBED_DIM, DEC_LSTM_HIDDEN)

        # PreNet — always-on dropout preserves stochasticity (Tacotron-2 design)
        prenet = []
        in_dim = N_MELS
        for _ in range(PRENET_LAYERS):
            prenet += [nn.Linear(in_dim, PRENET_DIM), nn.ReLU(), nn.Dropout(0.5)]
            in_dim = PRENET_DIM
        self.prenet = nn.Sequential(*prenet)

        # Stacked LSTMCells
        self.lstm_cells = nn.ModuleList([
            nn.LSTMCell(
                input_size=PRENET_DIM + ENC_OUT_DIM if i == 0 else DEC_LSTM_HIDDEN,
                hidden_size=DEC_LSTM_HIDDEN,
            )
            for i in range(DEC_LSTM_LAYERS)
        ])

        # Attention
        self.attention    = LocationAttention()
        self.attn_key_proj = nn.Linear(ENC_OUT_DIM, ATTN_DIM, bias=False)

        # Output heads
        proj_in_dim = DEC_LSTM_HIDDEN + ENC_OUT_DIM   # 2560
        self.mel_proj  = nn.Linear(proj_in_dim, N_MELS)
        self.gate_proj = nn.Linear(proj_in_dim, 1)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.emotion_embed.weight, std=0.01)
        _init_linear(self.emotion_proj)
        for m in self.prenet:
            if isinstance(m, nn.Linear):
                _init_linear(m)
        for cell in self.lstm_cells:
            _init_lstm_cell(cell)
        _init_linear(self.attn_key_proj)
        _init_linear(self.mel_proj)
        _init_linear(self.gate_proj)

    def _init_states(self, B, emotion_ids, device):
        """Zero hidden/cell states; seed layer-0 hidden with emotion vector."""
        emo = F.relu(self.emotion_proj(self.emotion_embed(emotion_ids)))
        h = [torch.zeros(B, DEC_LSTM_HIDDEN, device=device) for _ in range(DEC_LSTM_LAYERS)]
        c = [torch.zeros(B, DEC_LSTM_HIDDEN, device=device) for _ in range(DEC_LSTM_LAYERS)]
        h[0] = emo
        return h, c

    def forward(self, enc_out, emotion_ids, mel_targets):
        """
        Teacher-forced training pass.

        Args:
            enc_out     : (B, L, 1024)
            emotion_ids : (B,)
            mel_targets : (B, N_MELS, T)
        Returns:
            mel_outputs : (B, N_MELS, T)
            gate_logits : (B, T)
            attn_hist   : (B, T, L)
        """
        B, L, _ = enc_out.shape
        T       = mel_targets.shape[2]
        device  = enc_out.device

        enc_keys = self.attn_key_proj(enc_out)   # (B, L, ATTN_DIM)
        h, c     = self._init_states(B, emotion_ids, device)

        prev_mel = torch.zeros(B, N_MELS, device=device)
        context  = torch.zeros(B, ENC_OUT_DIM, device=device)
        cum_attn = torch.zeros(B, L, device=device)

        mel_list, gate_list, attn_list = [], [], []

        for t in range(T):
            prenet_out   = self.prenet(prev_mel)
            lstm0_in     = torch.cat([prenet_out, context], dim=-1)
            h[0], c[0]   = self.lstm_cells[0](lstm0_in, (h[0], c[0]))

            context, attn_w = self.attention(h[0], enc_keys, enc_out, cum_attn)
            cum_attn = cum_attn + attn_w

            for i in range(1, DEC_LSTM_LAYERS):
                h[i], c[i] = self.lstm_cells[i](h[i-1], (h[i], c[i]))

            proj_in = torch.cat([h[-1], context], dim=-1)
            mel_t   = F.relu(self.mel_proj(proj_in))
            gate_t  = self.gate_proj(proj_in).squeeze(-1)

            mel_list.append(mel_t)
            gate_list.append(gate_t)
            attn_list.append(attn_w)

            prev_mel = mel_targets[:, :, t]   # teacher forcing

        return (
            torch.stack(mel_list,  dim=2),   # (B, N_MELS, T)
            torch.stack(gate_list, dim=1),   # (B, T)
            torch.stack(attn_list, dim=1),   # (B, T, L)
        )

    def infer(self, enc_out, emotion_ids, max_frames=1000, gate_threshold=0.5):
        """Autoregressive inference (no teacher forcing)."""
        B, L, _ = enc_out.shape
        device   = enc_out.device

        enc_keys = self.attn_key_proj(enc_out)
        h, c     = self._init_states(B, emotion_ids, device)

        prev_mel = torch.zeros(B, N_MELS, device=device)
        context  = torch.zeros(B, ENC_OUT_DIM, device=device)
        cum_attn = torch.zeros(B, L, device=device)

        mel_list, attn_list = [], []

        # Keep dropout ON during inference (Tacotron-2 paper recommendation)
        self.prenet.train()

        for _ in range(max_frames):
            prenet_out   = self.prenet(prev_mel)
            lstm0_in     = torch.cat([prenet_out, context], dim=-1)
            h[0], c[0]   = self.lstm_cells[0](lstm0_in, (h[0], c[0]))

            context, attn_w = self.attention(h[0], enc_keys, enc_out, cum_attn)
            cum_attn = cum_attn + attn_w

            for i in range(1, DEC_LSTM_LAYERS):
                h[i], c[i] = self.lstm_cells[i](h[i-1], (h[i], c[i]))

            proj_in = torch.cat([h[-1], context], dim=-1)
            mel_t   = F.relu(self.mel_proj(proj_in))
            gate_t  = self.gate_proj(proj_in).squeeze(-1)

            mel_list.append(mel_t)
            attn_list.append(attn_w)
            prev_mel = mel_t

            if torch.sigmoid(gate_t).min().item() > gate_threshold:
                break

        return (
            torch.stack(mel_list,  dim=2),   # (B, N_MELS, T)
            torch.stack(attn_list, dim=1),   # (B, T, L)
        )


# ------------------------------------------------------------------ #
#  PostNet                                                            #
# ------------------------------------------------------------------ #

class PostNet(nn.Module):
    """
    7-layer Conv1d residual refinement.

    Layers 0–5 : Conv(768, k=5) + BN + Tanh
    Layer  6   : Conv(→80, k=5) + BN  (no activation)
    Output     : mel_decoder + postnet_output  (residual)
    """

    def __init__(self):
        super().__init__()
        layers = []
        in_ch = N_MELS
        for i in range(POSTNET_LAYERS):
            out_ch = N_MELS if i == POSTNET_LAYERS - 1 else POSTNET_CH
            layers.append(nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=5, padding=2),
                nn.BatchNorm1d(out_ch),
            ))
            in_ch = out_ch
        self.layers = nn.ModuleList(layers)
        for seq in self.layers:
            _init_conv(seq[0])

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = mel
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < POSTNET_LAYERS - 1:
                x = torch.tanh(x)
        return mel + x   # residual


# ------------------------------------------------------------------ #
#  Top-level model                                                    #
# ------------------------------------------------------------------ #

class YorubaTTS(nn.Module):
    """
    Full Yoruba TTS model: Encoder → Attention-Decoder → PostNet.

    forward() : teacher-forced training
    infer()   : autoregressive synthesis
    save()    : save state dict to .pt + JSON sidecar
    load()    : load state dict from .pt
    """

    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.postnet  = PostNet()

    def forward(self, char_idx, tone_idx, emotion_ids, mel_targets, mel_lens):
        enc_out = self.encoder(char_idx, tone_idx)
        mel_dec, gate_logits, attn_hist = self.decoder(enc_out, emotion_ids, mel_targets)
        mel_post = self.postnet(mel_dec)
        return mel_dec, mel_post, gate_logits, attn_hist

    @torch.no_grad()
    def infer(self, char_idx, tone_idx, emotion_ids, max_frames=1000, gate_threshold=0.5):
        """Autoregressive inference. Returns (mel_postnet, attn_hist)."""
        enc_out = self.encoder(char_idx, tone_idx)
        mel_dec, attn_hist = self.decoder.infer(enc_out, emotion_ids, max_frames, gate_threshold)
        return self.postnet(mel_dec), attn_hist

    def save(self, path: str) -> None:
        path = Path(path)
        torch.save(self.state_dict(), str(path))
        meta = {
            "vocab_size": VOCAB_SIZE, "num_tones": NUM_TONES,
            "num_emotions": NUM_EMOTIONS, "n_mels": N_MELS,
        }
        with open(path.with_suffix(".json"), "w") as f:
            json.dump(meta, f, indent=2)

    def load(self, path: str, device: str = "cpu") -> None:
        state = torch.load(path, map_location=device, weights_only=True)
        self.load_state_dict(state)
        print(f"[model] Loaded checkpoint from {path}")

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

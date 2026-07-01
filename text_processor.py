"""
text_processor.py
=================
Converts raw Yoruba text strings into integer sequences that the TTS
encoder can consume, and back again.

Flow:
  raw text
    → normalize_yoruba()          (NFC, abbreviation expansion)
    → extract_emotion_tag()       (detect <happy> etc., default neutral)
    → tokenise()                  (digraphs first, then chars)
    → char → index lookup
    → [BOS, tok1, tok2, ..., EOS] as a list[int]

The inverse (sequence_to_text) is used for debugging.
"""

import re
import unicodedata
from yoruba_dict import (
    CHAR_TO_IDX, IDX_TO_CHAR,
    VOCAB, VOCAB_SIZE,
    PAD_IDX, BOS_IDX, EOS_IDX, UNK_IDX,
    YORUBA_DIGRAPHS,
    EMOTION_TAGS, EMOTION_TO_IDX, IDX_TO_EMOTION,
    DEFAULT_EMOTION, NUM_EMOTIONS,
    normalize_yoruba, extract_tone_sequence,
)


# ------------------------------------------------------------------ #
#  Emotion tag extraction                                             #
# ------------------------------------------------------------------ #

# Pattern that matches <emotion> at the start of a string
_EMOTION_RE = re.compile(
    r"^<(" + "|".join(e.strip("<>") for e in EMOTION_TAGS) + r")>\s*",
    re.IGNORECASE,
)


def extract_emotion_tag(text: str) -> tuple[str, str]:
    """
    If the text begins with an emotion tag like <happy>, remove it and
    return (emotion_name, cleaned_text).
    Otherwise return (DEFAULT_EMOTION, text).

    Example:
        "<happy>Ẹ káàbọ̀"  →  ("happy", "Ẹ káàbọ̀")
        "Ẹ káàbọ̀"         →  ("neutral", "Ẹ káàbọ̀")
    """
    match = _EMOTION_RE.match(text)
    if match:
        emotion = match.group(1).lower()
        cleaned = text[match.end():]
        return emotion, cleaned
    return DEFAULT_EMOTION, text


# ------------------------------------------------------------------ #
#  Tokeniser                                                          #
# ------------------------------------------------------------------ #

def tokenise(text: str) -> list[str]:
    """
    Split a normalised Yoruba string into a list of tokens.

    Digraphs (gb, kp and their case variants) are treated as a single
    token and are matched before individual characters.

    Example:
        "gbọ" → ["gb", "ọ"]
    """
    tokens: list[str] = []
    pos = 0
    while pos < len(text):
        # Try digraphs first (longest match)
        matched = False
        for dg in YORUBA_DIGRAPHS:
            if text[pos: pos + len(dg)] == dg:
                tokens.append(dg)
                pos += len(dg)
                matched = True
                break
        if not matched:
            tokens.append(text[pos])
            pos += 1
    return tokens


def tokens_to_indices(tokens: list[str]) -> list[int]:
    """Map each token string to its vocabulary index (UNK if absent)."""
    return [CHAR_TO_IDX.get(tok, UNK_IDX) for tok in tokens]


# ------------------------------------------------------------------ #
#  Public API                                                         #
# ------------------------------------------------------------------ #

def text_to_sequence(text: str) -> tuple[list[int], str]:
    """
    Convert a raw Yoruba text string to a padded integer sequence.

    Returns:
        indices  : list[int] with BOS prepended and EOS appended.
        emotion  : str emotion name ("neutral", "happy", etc.)

    The caller is responsible for padding batches to equal length.
    """
    # 1. Detect and strip emotion tag
    emotion, text = extract_emotion_tag(text)

    # 2. Unicode NFC + abbreviation expansion
    text = normalize_yoruba(text)

    # 3. Tokenise into grapheme units (digraphs handled here)
    tokens = tokenise(text)

    # 4. Convert to vocabulary indices
    indices = tokens_to_indices(tokens)

    # 5. Wrap with BOS and EOS markers
    return [BOS_IDX] + indices + [EOS_IDX], emotion


def sequence_to_text(indices: list[int]) -> str:
    """
    Inverse of text_to_sequence.  Converts indices back to a string,
    skipping BOS, EOS, and PAD tokens.
    """
    skip = {PAD_IDX, BOS_IDX, EOS_IDX}
    chars = [IDX_TO_CHAR.get(idx, "?") for idx in indices if idx not in skip]
    return "".join(chars)


def get_tone_sequence(text: str) -> list[int]:
    """
    Return a per-token tone ID list parallel to text_to_sequence().
    The BOS and EOS positions receive TONE_MID (1) by convention.
    """
    from yoruba_dict import TONE_MID
    _, text = extract_emotion_tag(text)
    text = normalize_yoruba(text)
    tones = extract_tone_sequence(text)
    # Pad for BOS and EOS
    return [TONE_MID] + tones + [TONE_MID]


def pad_sequences(
    batch: list[list[int]], pad_value: int = PAD_IDX
) -> tuple:
    """
    Pad a list of variable-length sequences to the same length.

    Returns:
        padded  : 2-D list (batch_size, max_len)
        lengths : list of original lengths (before padding)
    """
    lengths = [len(seq) for seq in batch]
    max_len = max(lengths)
    padded = [seq + [pad_value] * (max_len - len(seq)) for seq in batch]
    return padded, lengths


if __name__ == "__main__":
    samples = [
        "Ẹ káàbọ̀, ẹni tó wọlé!",
        "<happy>Gominah obinrin ẹyọ kan péré",
        "<sad>Inu ahboti ńlah ni Ahjahni ko gbogbo ahwọn",
        "kpẹlẹ kpọ́",          # digraph test
    ]
    for s in samples:
        seq, emo = text_to_sequence(s)
        back = sequence_to_text(seq)
        tones = get_tone_sequence(s)
        print(f"Input   : {s}")
        print(f"Emotion : {emo}")
        print(f"Indices : {seq}")
        print(f"Tones   : {tones}")
        print(f"Decoded : {back}")
        print()

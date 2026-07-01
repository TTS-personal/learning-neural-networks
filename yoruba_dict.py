"""
yoruba_dict.py
==============
Comprehensive dictionary of Yoruba language characters, tonal marks,
diacritics, digraphs, and emotion tags used throughout the TTS pipeline.

Yoruba is a tonal language with three lexical tones:
  - High tone  (´)  e.g. á, é, í, ó, ú
  - Low tone   (`)  e.g. à, è, ì, ò, ù
  - Mid tone   (¯ or unmarked)  e.g. a, e, i, o, u (or with macron ā)

Special under-dot letters are used for open vowel sounds:
  ọ (open-o), ẹ (open-e), ṣ (retroflex-s)

Digraphs treated as single phoneme units:
  gb  -- voiced bilabial-velar stop
  kp  -- voiceless bilabial-velar stop
"""

import unicodedata

# ------------------------------------------------------------------ #
#  Emotion tags that may be embedded in training text                 #
#  Format in transcript: <emotion>text</emotion>                      #
# ------------------------------------------------------------------ #
EMOTION_TAGS = ["<neutral>", "<happy>", "<sad>", "<angry>", "<question>"]

EMOTION_TO_IDX = {tag: i for i, tag in enumerate(EMOTION_TAGS)}
IDX_TO_EMOTION = {i: tag for tag, i in EMOTION_TO_IDX.items()}

# Number of distinct emotions (used to size the emotion embedding table)
NUM_EMOTIONS = len(EMOTION_TAGS)
DEFAULT_EMOTION = "neutral"

# ------------------------------------------------------------------ #
#  Tone categories                                                     #
# ------------------------------------------------------------------ #
# Tone is detected per-character from the Unicode combining accent.
TONE_HIGH  = 0   # acute accent  ´
TONE_MID   = 1   # unmarked / macron  ¯
TONE_LOW   = 2   # grave accent  `

NUM_TONES = 3

# Unicode combining diacritical marks used to detect tone
_ACUTE  = "́"   # combining acute accent  →  high tone
_GRAVE  = "̀"   # combining grave accent  →  low tone
_MACRON = "̄"   # combining macron        →  mid tone (explicit)

def get_tone(char: str) -> int:
    """Return TONE_HIGH / TONE_MID / TONE_LOW for a single character."""
    nfd = unicodedata.normalize("NFD", char)
    if _ACUTE in nfd:
        return TONE_HIGH
    if _GRAVE in nfd:
        return TONE_LOW
    return TONE_MID  # default: mid tone


# ------------------------------------------------------------------ #
#  Full Yoruba character inventory                                     #
# ------------------------------------------------------------------ #

# Padding / special tokens come first so index 0 is always <PAD>
_SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]

# Emotion tags are also part of the vocabulary
_EMOTION_VOCAB  = EMOTION_TAGS  # ["<neutral>", ...]

# Punctuation and whitespace
_PUNCT = [" ", ",", ".", "?", "!", ";", ":", "-", "'", '"', "(", ")", "/"]

# Digits
_DIGITS = list("0123456789")

# Basic Latin letters (lower and upper)
_LATIN_LOWER = list("abcdefghijklmnopqrstuvwxyz")
_LATIN_UPPER = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# Yoruba-specific letters — underdot variants and their combinations with tones
# Lowercase
_YORUBA_LOWER = [
    # open-e variants
    "ẹ", "ẹ́", "ẹ̀",
    # open-o variants
    "ọ", "ọ́", "ọ̀",
    # retroflex-s
    "ṣ",
    # nasal n with combining marks (used in some orthographies)
    "ń", "ǹ",
    # Standard vowels with high tone
    "á", "é", "í", "ó", "ú",
    # Standard vowels with low tone
    "à", "è", "ì", "ò", "ù",
    # Standard vowels with mid (macron) — explicit form
    "ā", "ē", "ī", "ō", "ū",
]

# Uppercase counterparts
_YORUBA_UPPER = [
    "Ẹ", "Ẹ́", "Ẹ̀",
    "Ọ", "Ọ́", "Ọ̀",
    "Ṣ",
    "Ń", "Ǹ",
    "Á", "É", "Í", "Ó", "Ú",
    "À", "È", "Ì", "Ò", "Ù",
    "Ā", "Ē", "Ī", "Ō", "Ū",
]

# Digraphs — must be processed BEFORE single characters during tokenisation
# Listed longest first so greedy matching works correctly
YORUBA_DIGRAPHS = ["gb", "kp", "Gb", "Kp", "GB", "KP"]

# Assemble the full vocabulary list (order matters: index 0 = <PAD>)
_ALL_VOCAB = (
    _SPECIAL_TOKENS
    + _EMOTION_VOCAB
    + _PUNCT
    + _DIGITS
    + _LATIN_LOWER
    + _LATIN_UPPER
    + _YORUBA_LOWER
    + _YORUBA_UPPER
    + YORUBA_DIGRAPHS
)

# Remove duplicates while preserving order
_seen = set()
VOCAB = []
for token in _ALL_VOCAB:
    if token not in _seen:
        VOCAB.append(token)
        _seen.add(token)

VOCAB_SIZE = len(VOCAB)

# Lookup tables
CHAR_TO_IDX: dict[str, int] = {ch: i for i, ch in enumerate(VOCAB)}
IDX_TO_CHAR: dict[int, str] = {i: ch for ch, i in CHAR_TO_IDX.items()}

# Convenience indices
PAD_IDX = CHAR_TO_IDX["<PAD>"]
BOS_IDX = CHAR_TO_IDX["<BOS>"]
EOS_IDX = CHAR_TO_IDX["<EOS>"]
UNK_IDX = CHAR_TO_IDX["<UNK>"]


# ------------------------------------------------------------------ #
#  Abbreviation expansion table (Yoruba common abbreviations)         #
# ------------------------------------------------------------------ #
ABBREVIATION_MAP = {
    "Dr.":   "Dókítà",
    "Prof.": "Ọjọ́gbọ́n",
    "Mr.":   "Ọgbẹ́ni",
    "Mrs.":  "Ìyá",
    "St.":   "Ìtẹ̀wọ́gbà",
    "%":     "ogorun",
    "&":     "àti",
    "+":     "àti",
    "=":     "dọ́gba",
}


# ------------------------------------------------------------------ #
#  Text normalisation helper                                          #
# ------------------------------------------------------------------ #
def normalize_yoruba(text: str) -> str:
    """
    Normalise a Yoruba string for consistent tokenisation.
    Steps:
      1. NFC Unicode normalisation (precomposed diacritics)
      2. Strip leading/trailing whitespace
      3. Collapse multiple spaces
      4. Expand known abbreviations
    Note: we do NOT lowercase here because uppercase letters carry
    meaning (e.g. proper nouns) and are part of the vocabulary.
    """
    # Precomposed form ensures e.g. ọ is a single codepoint, not e + combining-dot
    text = unicodedata.normalize("NFC", text)
    text = text.strip()

    # Collapse multiple whitespace characters
    import re
    text = re.sub(r"\s+", " ", text)

    # Expand abbreviations
    for abbr, expanded in ABBREVIATION_MAP.items():
        text = text.replace(abbr, expanded)

    return text


# ------------------------------------------------------------------ #
#  Tone sequence extractor                                            #
#  Returns a list of tone IDs parallel to the character sequence     #
# ------------------------------------------------------------------ #
def extract_tone_sequence(text: str) -> list[int]:
    """
    Given a raw text string, return a list of tone IDs (TONE_HIGH /
    TONE_MID / TONE_LOW) with one entry per *grapheme cluster*.
    The length matches what text_processor.text_to_sequence() returns.
    """
    import re
    tones = []

    # Handle digraphs as single units first
    pos = 0
    while pos < len(text):
        matched_digraph = False
        for dg in YORUBA_DIGRAPHS:
            if text[pos:pos + len(dg)] == dg:
                # Digraphs are typically mid-tone consonant clusters
                tones.append(TONE_MID)
                pos += len(dg)
                matched_digraph = True
                break
        if not matched_digraph:
            ch = text[pos]
            # Skip special-token markers (angle-bracket sequences)
            if ch == "<":
                end = text.find(">", pos)
                if end != -1:
                    tones.append(TONE_MID)
                    pos = end + 1
                    continue
            tones.append(get_tone(ch))
            pos += 1

    return tones


if __name__ == "__main__":
    print(f"Vocabulary size : {VOCAB_SIZE}")
    print(f"Number of tones : {NUM_TONES}")
    print(f"Number of emotions: {NUM_EMOTIONS}")
    print(f"First 20 tokens : {VOCAB[:20]}")
    sample = "Ẹ káàbọ̀, ẹni tó wọlé!"
    print(f"\nSample text     : {sample}")
    print(f"Normalised      : {normalize_yoruba(sample)}")
    print(f"Tone sequence   : {extract_tone_sequence(normalize_yoruba(sample))}")

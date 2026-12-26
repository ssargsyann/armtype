"""Frozen context-free v1 baseline: longest digraph first; no English lexicon."""

import re

# Keep these context-free mappings fixed so past baseline scores remain comparable.
VERSION = "rules-v1"
PAIRS = {
    "sh": "շ", "ch": "չ", "zh": "ժ", "kh": "խ", "gh": "ղ", "ts": "ծ",
    "dz": "ձ", "ev": "և", "vo": "ո", "ye": "ե", "a": "ա", "b": "բ",
    "c": "ց", "d": "դ", "e": "ե", "f": "ֆ", "g": "գ", "h": "հ",
    "i": "ի", "j": "ջ", "k": "կ", "l": "լ", "m": "մ", "n": "ն",
    "o": "ո", "p": "պ", "q": "ք", "r": "ր", "s": "ս", "t": "տ",
    "u": "ու", "v": "վ", "w": "վ", "x": "խ", "y": "յ", "z": "զ",
}
# Give the baseline one fixed reading for common ambiguous tokens.
SPECIAL = {"e": "է", "or": "որ"}


# Map one Latin word with fixed rules so its spelling gives the same result each time.
def _word(match):
    original = match.group()
    word = original.lower()
    # Apply whole-word exceptions before consuming the longest matching character pair.
    if word in SPECIAL:
        result = SPECIAL[word]
    else:
        pieces, i = [], 0
        while i < len(word):
            key = word[i:i + 2] if word[i:i + 2] in PAIRS else word[i]
            pieces.append(PAIRS.get(key, key))
            i += len(key)
        result = "".join(pieces)
    # Carry input capitalization to the output so uppercase words stay uppercase.
    if original.isupper() and len(original) > 1:
        return result.upper()
    return result[:1].upper() + result[1:] if original[0].isupper() else result


# Apply the frozen baseline to Latin words so punctuation and other text pass through.
def transliterate(text):
    result = re.sub(r"[A-Za-z]+", _word, text)
    # Standard sentence-start capitalization; does not inspect sentence meaning.
    return result[:1].upper() + result[1:]

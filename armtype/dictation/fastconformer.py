"""Decode short browser recordings with the verified Armenian INT8 model."""

from functools import lru_cache
import re

from armtype.dictation import SAMPLE_RATE, decode_recording
from armtype.transliteration.suggestions import ENDING, SPELLINGS, WORD

# Pin the evaluated model revision.
MODEL = "Vana-Labs/stt-fastconformer-armenian"
REVISION = "ec92cef52199c3874681321b13853e8fe602d23f"
SPOKEN_TERMS = {
    "գիթաբ": "GitHub", "գիթհաբ": "GitHub", "գիտհաբ": "GitHub",
    "փայթոն": "Python", "փայթն": "Python", "պայթոն": "Python",
}
ARMENIAN_ENDINGS = sorted(set(ENDING.values()), key=len, reverse=True)
ASHTARAK_TRAVEL = re.compile(
    r"\b((?:գնալու (?:եմ|ես|է|ենք|եք|են)|գնանք|գնացի|կգնամ|կգնանք|մեկնելու եմ|մեկնեցի)\s+)"
    r"(աշտարակ(?:ից|ում|ի)?)\b"
)


# Format the stable text after recognition without changing the acoustic model.
def format_dictation(text):
    # Capitalize the known place name in travel phrases and leave ordinary towers alone.
    city = SPELLINGS["ashtarak"]
    text = ASHTARAK_TRAVEL.sub(lambda match: match[1] + city + match[2][len(city):], text)
    text = re.sub(r"(?<=[^\W_]),(?=[^\W\d_])", ", ", text)

    # Keep exact technical terms and attach only supported Armenian endings.
    def restore(match):
        word = match[0].casefold()
        if word in SPOKEN_TERMS:
            return SPOKEN_TERMS[word]
        for ending in ARMENIAN_ENDINGS:
            if word.endswith(ending):
                stem = word.removesuffix(ending).removesuffix("-")
                if stem in SPOKEN_TERMS:
                    return f"{SPOKEN_TERMS[stem]}-{ending}"
        return match[0]

    return WORD.sub(restore, text)


# Reuse one CPU model per worker and fetch only the files needed for INT8 inference.
@lru_cache(maxsize=1)
def recognizer():
    from huggingface_hub import snapshot_download
    import onnx_asr
    import onnxruntime

    folder = snapshot_download(MODEL, revision=REVISION, cache_dir="/workspace/cache/huggingface/hub",
                               allow_patterns=["*.int8.onnx", "vocab.txt", "config.json", "nemo80.onnx"])
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return onnx_asr.load_model("nemo-conformer-rnnt", folder, quantization="int8",
                               sess_options=options, providers=["CPUExecutionProvider"])


def transcribe(audio, media_type):
    samples, error = decode_recording(audio, media_type)
    if error:
        return {"error": error}
    # An all-zero recording contains no signal to recognize.
    if not samples.any():
        return {"text": ""}
    text = recognizer().recognize(samples, sample_rate=SAMPLE_RATE).strip()
    return {"text": format_dictation(text)}

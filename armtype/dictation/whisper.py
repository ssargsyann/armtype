"""Run the Armenian dictation benchmark entirely on Modal."""

from functools import lru_cache
from pathlib import Path
import re
from statistics import median
from time import perf_counter
import unicodedata
from urllib.request import urlopen

from armtype.dictation import decode_recording


# Keep one loaded model per container and download its weights only to the Modal cache.
@lru_cache(maxsize=1)
def speech_model(model_id):
    from faster_whisper import WhisperModel

    return WhisperModel(model_id, device="cuda", compute_type="float16",
                        download_root="/workspace/cache/huggingface/hub")


# Return Armenian transcription and the duration used for latency comparisons.
def transcribe(audio, model_id, beam_size=5):
    segments, info = speech_model(model_id).transcribe(
        audio, language="hy", task="transcribe", beam_size=beam_size,
        temperature=0, condition_on_previous_text=False,
    )
    return "".join(segment.text for segment in segments).strip(), info.duration


def transcribe_recording(audio, media_type, model_id):
    samples, error = decode_recording(audio, media_type)
    if error:
        return {"error": error}
    if not samples.any():
        return {"text": ""}
    text, _ = transcribe(samples, model_id)
    return {"text": text}


# Match case and punctuation for reporting normalized CER and WER.
def normalize(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).casefold()))


# Measure a fixed portion of the public test set on Modal.
def benchmark(model_id):
    from io import BytesIO

    from jiwer import cer, wer

    # Read the public transcripts and stream WAV files in archive order without unpacking to disk.
    import csv
    from io import TextIOWrapper
    import tarfile

    base = "https://huggingface.co/datasets/google/fleurs/resolve/4683b04/data/hy_am"
    with urlopen(f"{base}/test.tsv", timeout=40) as response:
        references = {row[1]: (row[0], row[2]) for row in csv.reader(TextIOWrapper(response, encoding="utf-8"),
                                                                   delimiter="\t", quoting=csv.QUOTE_NONE)}
    clips, used = [], set()
    with urlopen(f"{base}/audio/test.tar.gz", timeout=60) as response:
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                file_name = Path(member.name).name
                if member.isfile() and file_name in references:
                    index, reference = references[file_name]
                    if index not in used:
                        with archive.extractfile(member) as wav:
                            clips.append((index, reference, wav.read()))
                        used.add(index)
                if len(clips) == 24:
                    break
    if len(clips) != 24:
        raise ValueError(f"Expected 24 unique FLEURS test utterances, found {len(clips)}")

    # Separate model initialization from decoding and compare beam sizes on identical audio.
    started = perf_counter()
    speech_model(model_id)
    load_seconds = perf_counter() - started
    transcribe(BytesIO(clips[0][2]), model_id, beam_size=1)
    results = {}
    for beam in (5, 1):
        samples = []
        for index, reference, audio in clips:
            started = perf_counter()
            output, duration = transcribe(BytesIO(audio), model_id, beam)
            samples.append({"index": index, "reference": reference, "text": output,
                            "audio_seconds": duration, "inference_seconds": perf_counter() - started})
        refs = [normalize(row["reference"]) for row in samples]
        outputs = [normalize(row["text"]) for row in samples]
        results[str(beam)] = {
            "wer": wer(refs, outputs), "cer": cer(refs, outputs),
            "median_ms": round(1000 * median(row["inference_seconds"] for row in samples), 1),
            "rtf": sum(row["inference_seconds"] for row in samples) / sum(row["audio_seconds"] for row in samples),
            "latin_reference_rows": sum(bool(re.search(r"[A-Za-z]", row["reference"])) for row in samples),
            "samples": samples,
        }
    return {"model": model_id, "dataset": "google/fleurs:hy_am:test", "clips": len(clips),
            "model_load_seconds": load_seconds, "beams": results}

"""Modal container and persistent storage for ArmType."""

from functools import lru_cache
import json
import os
from pathlib import Path
import re

import modal


# Read configuration and define images on the launcher side, where the project files are available.
if modal.is_local():
    ROOT = Path(__file__).resolve().parents[1]
    CONFIG = json.loads((ROOT / "configs" / "remote.json").read_text(encoding="utf-8"))
    CONFIG.update(
        modal_app=os.getenv("ARMTYPE_MODAL_APP") or CONFIG["modal_app"],
        modal_volume=os.getenv("ARMTYPE_MODAL_VOLUME") or CONFIG["modal_volume"],
        asr_backend=os.getenv("ARMTYPE_ASR_BACKEND") or "fastconformer",
        enable_admin=os.getenv("ARMTYPE_ENABLE_ADMIN") == "1",
        ephemeral_db=os.getenv("ARMTYPE_EPHEMERAL_DB") == "1",
    )
    if CONFIG["asr_backend"] not in {"fastconformer", "faster-whisper"}:
        raise ValueError("ARMTYPE_ASR_BACKEND must be fastconformer or faster-whisper.")
    TRAINING_CONFIG = json.loads((ROOT / "configs" / "training.json").read_text(encoding="utf-8"))
    base_image = modal.Image.from_dockerfile(str(ROOT / "docker" / "Dockerfile")).env(
        {"ARMTYPE_CONFIG": json.dumps(CONFIG)}
    )
    # Use the minimal image for CPU jobs so data checks do not require ML packages.
    cpu_image = (
        base_image.env({"PYTHONPATH": "/opt/armtype"})
        .add_local_dir(str(ROOT / "armtype"), remote_path="/opt/armtype/armtype")
    )
    # Build the verified dictionary once in the web image for predictable startup.
    web_image = (
        base_image.pip_install("fastapi==0.165.0", "symspellpy==6.10.2")
        .add_local_file(str(ROOT / "armtype" / "transliteration" / "spelling.py"),
                        "/opt/armtype-spelling.py", copy=True)
        .run_commands("python /opt/armtype-spelling.py")
        .env({"PYTHONPATH": "/opt/armtype",
              "ARMTYPE_ADMIN_SECRET_NAME": os.getenv("ARMTYPE_ADMIN_SECRET_NAME", "")})
        .add_local_dir(str(ROOT / "armtype"), remote_path="/opt/armtype/armtype")
        .add_local_file(str(ROOT / "infra" / "web.py"), remote_path="/opt/armtype/armtype_web.py")
        .add_local_file(str(ROOT / "docs" / "THIRD_PARTY_NOTICES.md"),
                        remote_path="/opt/armtype/docs/THIRD_PARTY_NOTICES.md")
    )
    # Install ML dependencies in the remote image so the local launcher stays lightweight.
    image = (
        base_image.pip_install_from_requirements(str(ROOT / "requirements" / "remote.txt"))
        .env({"HF_HOME": "/workspace/cache/huggingface", "PYTHONPATH": "/opt/armtype", "ARMTYPE_TRAINING_CONFIG": json.dumps(TRAINING_CONFIG)})
        .add_local_dir(str(ROOT / "armtype"), remote_path="/opt/armtype/armtype")
    )
    # Load only the same pinned dependencies needed by the production checkpoint.
    serving_image = (
        base_image.pip_install("torch==2.15.0", "transformers==5.23.0", "sentencepiece==0.2.3")
        .env({"HF_HOME": "/workspace/cache/huggingface", "PYTHONPATH": "/opt/armtype"})
        .add_local_dir(str(ROOT / "armtype"), remote_path="/opt/armtype/armtype")
    )
# Read the injected remote configuration so container imports do not access local paths.
else:
    CONFIG = json.loads(os.environ["ARMTYPE_CONFIG"])
    base_image = None
    cpu_image = None
    web_image = None
    image = None
    serving_image = None

# Bind the configured app and Volume so every job uses the same remote workspace.
app = modal.App(CONFIG["modal_app"])
storage = modal.Volume.from_name(CONFIG["modal_volume"], create_if_missing=True)

# Build only the existing speech packages and CUDA 12 libraries needed by CTranslate2.
if modal.is_local():
    speech_image = (
        base_image.pip_install("faster-whisper==1.2.1", "jiwer==4.0.0", "nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*")
        .env({"PYTHONPATH": "/opt/armtype", "LD_LIBRARY_PATH":
              "/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:"
              "/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib"})
        .add_local_dir(str(ROOT / "armtype"), remote_path="/opt/armtype/armtype")
    )
else:
    speech_image = None


# Keep the speech job separate so a benchmark does not build the text-serving images.
speech_app = modal.App(f"{CONFIG['modal_app']}-speech")
SPEECH_GPUS = ["A10", "L4", "L40S"]


# Evaluate speech in an isolated job and save the per-clip report only in the Modal Volume.
@speech_app.function(image=speech_image, gpu=SPEECH_GPUS, volumes={"/workspace": storage},
              timeout=650, memory=8192)
def benchmark_dictation():
    from datetime import datetime, timezone

    from armtype.dictation.whisper import benchmark

    result = benchmark(CONFIG["dictation_model"])
    directory = Path("/workspace/runs") / "dictation"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / datetime.now(timezone.utc).strftime("fleurs-hy-%Y%m%d-%H%M%S-%f.json")
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    storage.commit()
    for stats in result["beams"].values():
        del stats["samples"]
    print("DICTATION_REPORT " + json.dumps({**result, "report": str(path)}))


# Write a CPU probe to verify that the remote container can persist files in the Volume.
@app.function(image=base_image, volumes={"/workspace": storage}, timeout=120)
def smoke():
    """Check a remote CPU container and persistent storage."""
    import platform
    from uuid import uuid4

    # Create standard Volume directories and commit a probe so persistence can be confirmed.
    root = Path("/workspace")
    for name in ("data/raw", "data/processed", "data/splits", "models", "runs", "cache"):
        (root / name).mkdir(parents=True, exist_ok=True)
    probe = root / "runs" / f"connection-{uuid4().hex}.json"
    result = {"python": platform.python_version(), "storage": str(root), "probe": str(probe)}
    probe.write_text(json.dumps(result, indent=2), encoding="utf-8")
    storage.commit()
    print(json.dumps(result, indent=2))
    return result


# Check CUDA and remote package versions before allocating time for training.
@app.function(
    image=image,
    gpu=CONFIG["gpu"],
    volumes={"/workspace": storage},
    timeout=300,
    memory=8192,
)
def gpu_check():
    """Validate the training runtime on Modal without downloading a model."""
    import importlib.metadata

    import torch

    # Fail the readiness probe early when the configured GPU is unavailable.
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the Modal container")
    result = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "transformers": importlib.metadata.version("transformers"),
        "storage": "/workspace",
    }
    print(json.dumps(result, indent=2))
    return json.dumps(result)


# Dispatch the frozen comparison to remote CPU so data and predictions stay on Modal.
@app.function(image=cpu_image, volumes={"/workspace": storage}, timeout=180)
def diagnostic():
    """Create the draft diagnostic and evaluate frozen baselines on remote CPU."""
    from armtype.evaluation.diagnostic import run

    result = run()
    storage.commit()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return json.dumps(result, ensure_ascii=False)


# Inspect the corpus on remote CPU and commit the cached source for later jobs.
@app.function(image=cpu_image, volumes={"/workspace": storage}, timeout=1200, memory=2048)
def inspect_source():
    from armtype.data.sources import inspect

    result = inspect()
    storage.commit()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return json.dumps(result, ensure_ascii=False)


# Build and commit the pilot dataset so separate training jobs can read its splits.
@app.function(image=cpu_image, volumes={"/workspace": storage}, timeout=600, memory=4096)
def prepare_data():
    from armtype.data.prepare import run

    result = run()
    storage.commit()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return json.dumps(result, ensure_ascii=False)


# Validate and commit the chat-pair extension using the existing CPU image and Volume.
@app.function(image=cpu_image, volumes={"/workspace": storage}, timeout=180, memory=2048)
def prepare_chat(payload_base64: str):
    from armtype.data.prepare import prepare_chat_pairs

    report = prepare_chat_pairs(payload_base64)
    storage.commit()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


# Install the Parquet reader only for this data job; the text and GPU images stay lightweight.
final_data_image = (
    base_image.pip_install("pyarrow==23.0.1")
    .env({"PYTHONPATH": "/opt/armtype"})
    .add_local_dir(str(ROOT / "armtype"), remote_path="/opt/armtype/armtype")
) if modal.is_local() else None


# Materialize or verify the final dataset on Modal CPU without invoking a training function.
@app.function(image=final_data_image, volumes={"/workspace": storage}, timeout=1500, memory=6144, cpu=2)
def prepare_final(verify_only: bool = False):
    from armtype.data.prepare_final import run

    report = run(verify_only=verify_only)
    if not verify_only:
        storage.commit()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report



# Verify prepared splits on remote CPU before using them for training.
@app.function(image=cpu_image, volumes={"/workspace": storage}, timeout=180, memory=2048)
def inspect_data():
    from armtype.data.prepare import inspect_prepared

    result = inspect_prepared()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return json.dumps(result, ensure_ascii=False)


# Download base weights on remote CPU so model files are ready when a GPU job starts.
@app.function(image=image, volumes={"/workspace": storage}, timeout=900, memory=4096)
def cache_model():
    from armtype.training.pilot import cache_base

    result = cache_base()
    storage.commit()
    print(json.dumps(result, indent=2))
    return json.dumps(result)


# Launch the bounded GPU pilot with the shared Volume so training artifacts persist.
@app.function(image=image, gpu=CONFIG["gpu"], volumes={"/workspace": storage},
              timeout=1800, memory=16384)
def train_pilot():
    from armtype.training.pilot import run

    result = run(storage.commit)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return json.dumps(result, ensure_ascii=False)


# Run the approved natural-chat continuation on Modal without changing the main training profile.
@app.function(image=image, gpu=CONFIG["gpu"], volumes={"/workspace": storage},
              timeout=1800, memory=16384, max_containers=1)
def train_natural_job(settings: dict):
    from armtype.training.pilot import run

    result = run(storage.commit, settings=settings)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


# Load the dedicated lightweight configuration on the workstation and hand it to Modal.
@app.local_entrypoint()
def train_natural():
    overrides = json.loads((ROOT / "configs" / "training-natural.json").read_text(encoding="utf-8"))
    train_natural_job.remote(TRAINING_CONFIG | overrides)


# Evaluate an explicitly named checkpoint on a GPU without allowing Volume writes.
@app.function(image=image, gpu=CONFIG["gpu"], volumes={"/workspace": storage.with_mount_options(read_only=True)},
              timeout=1200, memory=16384)
def evaluate_saved_pilot(checkpoint: str):
    from armtype.evaluation.saved_pilot import run

    if not checkpoint:
        raise ValueError("Specify a checkpoint to evaluate")
    selected = _checkpoint(Path("/workspace/models/armtype-byt5"), checkpoint)
    result = run(selected, _convert_model_texts, _convert_texts)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


# Run weight interpolation on an isolated GPU with read-only access to the checkpoint volume.
@app.function(image=image, gpu=list(dict.fromkeys((CONFIG["gpu"], "L4", "A10"))), volumes={"/workspace": storage.with_mount_options(read_only=True)},
              timeout=1800, memory=16384)
def evaluate_interpolation():
    from armtype.evaluation.saved_pilot import interpolate

    # Resolve the two fixed inputs so the experiment cannot change the live model pointer.
    root = Path("/workspace/models/armtype-byt5")
    active = _checkpoint(root, "pilot-v4-context-expanded-v1")
    adapted = _checkpoint(root, "pilot-v4-contextual-v2")
    return interpolate(active, adapted, _convert_model_texts)


# Emit one machine-readable report with the first job's startup overhead accounted for.
@app.local_entrypoint()
def compare_interpolation():
    from time import perf_counter

    # Include the first call's container startup, scheduling, and remote response overhead.
    started = perf_counter()
    result = evaluate_interpolation.remote()
    result["first_modal_call_overhead_ms"] = round((perf_counter() - started - result["job_seconds"]) * 1000, 1)
    print("INTERPOLATION_REPORT " + json.dumps(result, ensure_ascii=True))


# Launch the small GPU memorization test so its results can be reviewed before a longer run.
@app.function(image=image, gpu=CONFIG["gpu"], volumes={"/workspace": storage},
              timeout=900, memory=16384)
def sanity32():
    from armtype.training.sanity import run

    result = run(storage.commit)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return json.dumps(result, ensure_ascii=False)


# Reuse the loaded tokenizer and model across requests handled by one Modal container.
@lru_cache(maxsize=1)
def _conversion_model(checkpoint: Path):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    settings = json.loads((checkpoint / "armtype_config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, local_files_only=True).to("cuda").eval()
    return tokenizer, model, settings["prefix"]


# Resolve only a checkpoint directly inside the model directory.
def _checkpoint(root: Path, selected: str = "") -> Path:
    root = root.resolve()
    if selected and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", selected):
        raise ValueError("Use a saved checkpoint name")
    path = root / selected if selected else Path(
        json.loads((root / "latest.json").read_text(encoding="utf-8"))["checkpoint"]
    )
    path = path.resolve()
    if path.parent != root or not (path / "armtype_config.json").is_file():
        raise ValueError("The selected ArmType checkpoint is missing or invalid")
    return path


# Publish a specifically named checkpoint only when the separate operator action is invoked.
@app.function(image=cpu_image, volumes={"/workspace": storage}, timeout=120)
def publish_pilot(checkpoint: str):
    from uuid import uuid4

    # Validate the exported weights and find an existing training report before changing the pointer.
    root = Path("/workspace/models/armtype-byt5")
    if not checkpoint:
        raise ValueError("Specify a checkpoint to publish")
    selected = _checkpoint(root, checkpoint)
    report = Path("/workspace/runs") / f"byt5-{selected.name}" / "training-metrics.json"
    if not report.is_file():
        report = report.with_name("metrics.json")
    if not (selected / "model.safetensors").is_file() or not report.is_file():
        raise ValueError("The checkpoint export or training report is missing")

    # Write a complete pointer atomically and commit it after the explicit publish request.
    result = {"checkpoint": str(selected), "metrics": str(report)}
    pending = root / f".latest-{uuid4().hex}.json"
    pending.write_text(json.dumps(result, indent=2), encoding="utf-8")
    pending.replace(root / "latest.json")
    storage.commit()
    print(json.dumps(result))


# Preserve layout and non-Latin input, with one targeted retry for unfinished mixed-script text.
def _convert_texts(texts, decode):
    requests = []
    segments = []
    positions = []
    for index, text in enumerate(texts):
        # Separate line breaks and keep surrounding whitespace out of model inputs.
        pieces = re.split(r"(\r\n|\r|\n)", text)
        request = {"pieces": pieces, "tokens": 0, "completed": True, "decoded": False, "retried": False}
        requests.append(request)
        for offset in range(0, len(pieces), 2):
            piece = pieces[offset]
            body = piece.strip()
            if not re.search(r"[A-Za-z]", body):
                continue
            # Record the original margins so decoded text can replace only the segment body.
            left = len(piece) - len(piece.lstrip())
            right = len(piece.rstrip())
            positions.append((index, offset, piece[:left], piece[right:]))
            segments.append(body)
            request["decoded"] = True

    # Decode only Latin-containing bodies and queue at most one valid boundary retry per request.
    retry_texts = []
    retry_positions = []
    for source, position, prediction in zip(segments, positions, decode(segments), strict=True):
        index, offset, left, right = position
        value, complete, tokens = prediction
        request = requests[index]
        request["tokens"] += tokens
        if complete:
            request["pieces"][offset] = left + value + right
            continue
        # Split only a single unspaced transition followed by an already-Armenian suffix.
        boundary = re.split(r"(?<=[A-Za-z])(?=[\u0531-\u0587])", source)
        if len(boundary) == 2 and not re.search(r"[A-Za-z]", boundary[1]) and not request["retried"]:
            request["retried"] = True
            retry_positions.append((position, boundary[1]))
            retry_texts.append(boundary[0])
        else:
            request["completed"] = False

    # Keep the existing Armenian suffix only when the new decode actually finishes.
    for (position, suffix), prediction in zip(retry_positions, decode(retry_texts), strict=True):
        index, offset, left, right = position
        value, complete, tokens = prediction
        request = requests[index]
        request["tokens"] += tokens
        if complete:
            request["pieces"][offset] = left + value.rstrip() + " " + suffix + right
        else:
            request["completed"] = False

    # Return the original input with a failure status when a complete conversion is unavailable.
    return [
        {"text": "".join(request["pieces"]) if request["completed"] else source,
         "finish_reason": ("eos" if request["decoded"] else "passthrough") if request["completed"] else "length",
         "truncated": not request["completed"], "generated_tokens": request["tokens"],
         "retried": request["retried"]}
        for source, request in zip(texts, requests, strict=True)
    ]


# Identify contiguous Armenian words, including the spaces inside an existing phrase.
_WRITTEN_ARMENIAN = re.compile(r"[Ա-Ֆա-ֆև]+(?:[ \t]+[Ա-Ֆա-ֆև]+)*")
_WRITTEN_BOUNDARY = re.compile(r"(?<=[:։՝;!?])(?=[ \t]+)|(?<=\n)|(?=\n)")
_LATIN_LETTER = re.compile(r"[A-Za-z]")


# Check that already-written Armenian phrases appear unchanged and in source order.
def _copies_armenian(literals, output):
    offset = 0
    for literal in literals:
        pattern = r"(?<![Ա-Ֆա-ֆև])" + re.escape(literal) + r"(?![Ա-Ֆա-ֆև])"
        match = re.search(pattern, output[offset:])
        if not match:
            return False
        offset += match.end()
    return True


# Keep already-written Armenian intact when a mixed-script conversion changes it.
def _protect_written_armenian(texts, convert):
    results = convert(texts)
    for index, (source, result) in enumerate(zip(texts, results, strict=True)):
        literals = _WRITTEN_ARMENIAN.findall(source)
        if not literals or not _LATIN_LETTER.search(source) or _copies_armenian(literals, result["text"]):
            continue

        # Retry at clear punctuation boundaries without feeding Armenian-only pieces through the model.
        parts = _WRITTEN_BOUNDARY.split(source)
        candidate = None
        tokens = result["generated_tokens"]
        if len(parts) > 1 and all(not (_LATIN_LETTER.search(p) and _WRITTEN_ARMENIAN.search(p)) for p in parts):
            converted = convert(parts)
            tokens += sum(part["generated_tokens"] for part in converted)
            joined = "".join(part["text"] for part in converted)
            if not any(part["truncated"] for part in converted) and _copies_armenian(literals, joined):
                candidate = joined

        # Keep the sentence together for inline text, restoring the literals only after checking every marker.
        if candidate is None:
            markers = [f"ZZARMKEEP{number:02d}_908" for number in range(len(literals))]
            if all(marker not in source for marker in markers):
                pending = iter(markers)
                masked = _WRITTEN_ARMENIAN.sub(lambda _: next(pending), source)
                [attempt] = convert([masked])
                tokens += attempt["generated_tokens"]
                text = attempt["text"]
                matches = [
                    list(re.finditer(r"(?<![A-Za-z0-9_])" + re.escape(marker) + r"(?![A-Za-z0-9_])", text))
                    for marker in markers
                ]
                if not attempt["truncated"] and all(len(group) == 1 for group in matches):
                    starts = [group[0].start() for group in matches]
                    if starts == sorted(starts):
                        for marker, literal in zip(markers, literals, strict=True):
                            text = text.replace(marker, literal)
                        if _copies_armenian(literals, text):
                            candidate = text

        # If neither bounded retry is reliable, return the exact original instead of a corrupted conversion.
        results[index] = {**result, "text": source if candidate is None else candidate,
                          "finish_reason": "preservation_failed" if candidate is None else "eos",
                          "truncated": False, "generated_tokens": tokens, "retried": True}
    return results


# Decode bounded batches so the production and evaluation paths use the same conversion behavior.
def _convert_model_texts(texts, tokenizer, model, prefix, limit=896, batch_size=8):
    import torch

    # Keep generation in FP32 and count tokens up to the first end marker, excluding padding.
    def decode(bodies):
        predictions = []
        with torch.inference_mode():
            for start in range(0, len(bodies), batch_size):
                batch = tokenizer([prefix + body for body in bodies[start:start + batch_size]],
                                  padding=True, return_tensors="pt").to(model.device)
                output = model.generate(**batch, max_new_tokens=limit, num_beams=1, do_sample=False, use_cache=True)
                strings = tokenizer.batch_decode(output, skip_special_tokens=True)
                for value, ids in zip(strings, output.tolist(), strict=True):
                    sequence = ids[1:]
                    complete = tokenizer.eos_token_id in sequence
                    count = sequence.index(tokenizer.eos_token_id) + 1 if complete else len(sequence)
                    predictions.append((value, complete, count))
        return predictions

    # Apply literal protection around the same formatting and generation pipeline.
    def convert(batch):
        return _convert_texts(batch, decode)

    return _protect_written_armenian(texts, convert)


# Prefer the configured GPU, but allow smaller compatible workers when it is unavailable.
@app.function(
    image=serving_image,
    gpu=list(dict.fromkeys((CONFIG["gpu"], "L4", "A10"))),
    volumes={"/workspace": storage.with_mount_options(read_only=True)},
    timeout=120,
    memory=8192,
    # Keep Modal's default unless a measured idle window is configured.
    scaledown_window=CONFIG.get("gpu_idle_seconds"),
)
def convert(text: str, checkpoint: str = ""):
    if not text.strip():
        raise ValueError("Enter text to convert")

    # Allow an explicit candidate without changing which checkpoint is served by default.
    from time import perf_counter
    initialized = perf_counter()
    import torch

    selected = _checkpoint(Path("/workspace/models/armtype-byt5"), checkpoint)
    tokenizer, model, prefix = _conversion_model(selected)
    torch.cuda.synchronize()
    started = perf_counter()
    result = _convert_model_texts([text], tokenizer, model, prefix)[0]
    torch.cuda.synchronize()

    # Report which saved weights were selected and keep the existing timing and limit fields.
    return {**result, "checkpoint": selected.name, "max_new_tokens": 896,
            "setup_ms": round((started - initialized) * 1000, 1),
            "inference_ms": round((perf_counter() - started) * 1000, 1)}


# Decode the launcher argument locally so quotes and Armenian text survive Windows argument parsing.
@app.local_entrypoint()
def convert_text(text_base64: str, checkpoint: str = ""):
    from base64 import b64decode

    source = b64decode(text_base64, validate=True).decode("utf-8")
    if not source.strip():
        raise ValueError("Enter text to convert")
    print(json.dumps(convert.remote(source, checkpoint), ensure_ascii=False))


# Build a small CPU image for the Armenian ONNX model, separate from both GPU runtimes.
if modal.is_local():
    dictation_image = (
        base_image.pip_install("onnx-asr[cpu]", "huggingface-hub", "av")
        .env({"PYTHONPATH": "/opt/armtype"})
        .add_local_dir(str(ROOT / "armtype"), remote_path="/opt/armtype/armtype")
    )
else:
    dictation_image = None


# Select the worker image and hardware together so the default CPU editor stays lightweight.
use_whisper = CONFIG["asr_backend"] == "faster-whisper"


@app.function(image=speech_image if use_whisper else dictation_image,
              gpu=SPEECH_GPUS if use_whisper else None,
              cpu=4, memory=8192 if use_whisper else 4096, timeout=90, volumes={"/workspace": storage})
def dictate(audio: bytes, media_type: str):
    if use_whisper:
        from armtype.dictation.whisper import transcribe_recording

        return transcribe_recording(audio, media_type, CONFIG["dictation_model"])
    from armtype.dictation.fastconformer import transcribe

    return transcribe(audio, media_type)


# Hydration requires the editor to declare the same Secret reference in both processes.
secret_name = os.getenv("ARMTYPE_ADMIN_SECRET_NAME") if CONFIG["enable_admin"] else None
if modal.is_local() and CONFIG["enable_admin"] and (not secret_name or CONFIG["ephemeral_db"]):
    raise ValueError("Admin access requires a Modal Secret and persistent account storage.")
admin_secrets = [modal.Secret.from_name(secret_name, required_keys=["ARMTYPE_ADMIN_USER_ID"])] if secret_name else []

# Expose the editor in Modal and keep a single writer for the SQLite snapshot.
@app.function(image=web_image, volumes={"/workspace": storage}, max_containers=1, timeout=180, memory=1536,
              secrets=admin_secrets)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def editor():
    from armtype_web import create_site
    from armtype.transliteration.spelling import ArmenianDictionary

    # Temporary editor runs keep test accounts out of the production Volume.
    ui = Path("/opt/armtype/armtype/ui")
    database = "/tmp/armtype.sqlite3" if CONFIG["ephemeral_db"] else "/workspace/web/armtype.sqlite3"
    commit = (lambda: None) if CONFIG["ephemeral_db"] else storage.commit
    admin_id = int(os.getenv("ARMTYPE_ADMIN_USER_ID") or "0") if CONFIG["enable_admin"] else 0
    return create_site(ui, database, commit, convert.remote, dictionary=ArmenianDictionary(),
                       dictate=dictate.remote, notices="/opt/armtype/docs/THIRD_PARTY_NOTICES.md",
                       admin_user_id=admin_id or None, admin_template=ui / "admin.html")

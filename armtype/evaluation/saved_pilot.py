"""Compare an explicitly selected saved checkpoint without publishing it."""

import gc
import json
from pathlib import Path
import time

from armtype.paths import require_modal
from armtype.training.pilot import read_data, score_text_split


# Score the ambiguous word in its aligned position and English at its original spelling.
def contextual_scores(rows, predictions):
    import re
    from armtype.transliteration.suggestions import WORD, align, build_suggestions

    # Evaluate raw output and the current contextual postprocessor independently.
    scores = {kind: {} for kind in ("raw", "editor_rules")}
    for row in rows:
        raw = predictions[row["id"]]
        for kind, output in (("raw", raw), ("editor_rules", build_suggestions(row["input"], raw)["text"])):
            category = row["category"]
            count = scores[kind].setdefault(category, {"correct": 0, "total": 0})
            focus = row["focus"]
            if category == "english-line":
                correct = output == row["input"]
            elif category == "english-span":
                correct = bool(re.search(r"(?<!\w)" + re.escape(focus) + r"(?!\w)", output))
            else:
                # Align against the target so the wrong occurrence cannot get credit.
                gold = list(WORD.finditer(row["target"]))
                produced = list(WORD.finditer(output))
                position = next(i for i, word in enumerate(gold) if word.group() == focus)
                pairs = align(gold, produced)
                correct = any(i == position and produced[j].group().casefold() == focus.casefold()
                              for j, i in pairs.items())
            count["total"] += 1
            count["correct"] += bool(correct)
    return scores


# Verify the saved checkpoint and score its actual serving path without Volume writes.
def run(checkpoint, convert_model_texts, convert_texts):
    require_modal()
    import torch
    from safetensors import safe_open
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    from armtype.data.prepare import sha256
    from armtype.evaluation.checks import check_conversion, release_cases
    from armtype.evaluation.diagnostic import mixed_comparison, score_mixed_comparison
    from armtype.evaluation.metrics import evaluate
    from armtype.transliteration.rules import transliterate

    # Check the selected run metadata and both the historical and natural test snapshots.
    root = Path('/workspace')
    directory = root / 'runs' / f'byt5-{checkpoint.name}'
    cfg = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
    history = json.loads((directory / 'history.json').read_text(encoding='utf-8'))
    if not history or history[-1]['step'] != cfg['max_steps']:
        raise ValueError('Checkpoint training was incomplete')
    settings = json.loads((checkpoint / 'armtype_config.json').read_text(encoding='utf-8'))
    if settings['prefix'] != cfg['prefix']:
        raise ValueError('Checkpoint and run configuration prefixes differ')
    structural_checks = check_conversion(convert_texts)
    data, _ = read_data(cfg)
    cases, previous, held_out, _ = mixed_comparison(root)
    tests = {'release-probes': release_cases()}
    for version, count, expected in (
        ('chat-natural-v1', 13, '09fa5297434d7ee1a0a5c8846f20e2662fe4089be9b63cbce211364c20cd47f3'),
        ('chat-natural-v2', 100, '3bd8feea49c349d86384aa38998c0b1ba2a1f8a817dd5406c595d9fe40236926'),
        ('pilot-v4', 705, 'c1242273f69edbd10e55a65f93f346266e892d4fe4319897d34084b3c0f6612a'),
    ):
        path = root / 'data/splits' / version / 'test.jsonl'
        if sha256(path) != expected:
            raise ValueError(f'{version} test snapshot changed')
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        if len(rows) != count or len({row['id'] for row in rows}) != count:
            raise ValueError(f'{version} test count changed')
        tests[version] = rows

    # Load the tokenizer once and use the same generation limit as the public command.
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    batch_size = cfg['generation_batch_size']
    limit = 896
    started = time.monotonic()

    # Preserve the validation loss comparison for saved-run inspection.
    def validation_loss(model):
        model.eval()
        total = tokens = examples = 0
        with torch.inference_mode():
            for start in range(0, len(data['validation']), cfg['eval_batch_size']):
                rows = data['validation'][start:start + cfg['eval_batch_size']]
                batch = tokenizer([cfg['prefix'] + r['input'] for r in rows], padding=True, return_tensors='pt').to('cuda')
                labels = tokenizer(text_target=[r['target'] for r in rows], padding=True, return_tensors='pt').to('cuda')
                ids = labels.input_ids.masked_fill(labels.attention_mask == 0, -100)
                count = int(labels.attention_mask.sum())
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = model(**batch, labels=ids).loss
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite validation loss')
                total += float(loss) * count
                tokens += count
                examples += len(rows)
        return {'loss': total / tokens, 'examples': examples, 'label_tokens': tokens}

    # Decode the frozen examples through the same wrapper used by ConvertText.
    def predict(model, rows, label):
        predictions = {}
        capped = retried = 0
        for start in range(0, len(rows), batch_size):
            selected = rows[start:start + batch_size]
            outputs = convert_model_texts([row['input'] for row in selected], tokenizer, model,
                                          cfg['prefix'], limit, batch_size)
            for row, result in zip(selected, outputs, strict=True):
                predictions[row['id']] = result['text']
                capped += result['truncated']
                retried += result['retried']
            if start % (batch_size * 20) == 0:
                print(f'{label} {min(start + batch_size, len(rows))}/{len(rows)}', flush=True)
        return predictions, capped, retried

    # Compare the base and the selected weights without downloading or mutating artifacts.
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg['base']['snapshot'], local_files_only=True).to('cuda')
    before = validation_loss(model)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, local_files_only=True).to('cuda')
    after = validation_loss(model)
    print('RELOADED_VALIDATION ' + json.dumps({'before': before, 'after': after}), flush=True)

    # Verify each serialized tensor before evaluating the loaded model.
    state = model.state_dict()
    tensor_count = 0
    with safe_open(checkpoint / 'model.safetensors', framework='pt', device='cpu') as handle:
        for key in handle.keys():
            if key not in state or not torch.equal(state[key].detach().cpu(), handle.get_tensor(key)):
                raise AssertionError(f'Loaded tensor differs from checkpoint: {key}')
            tensor_count += 1
    del state
    diagnostic, capped, retried = predict(model, cases, 'DIAGNOSTIC')
    mixed = score_mixed_comparison(cases, diagnostic, previous, held_out)
    scores = {}
    failures = []
    for name, rows in tests.items():
        predictions, cap_hits, retries = predict(model, rows, name.upper())
        scores[name] = {'examples': len(rows), 'cap_hits': cap_hits, 'retries': retries,
                        **score_text_split(rows, predictions)}
        if name == 'release-probes':
            failures = [
                {'id': row['id'], 'input': row['input'], 'target': row['target'], 'prediction': predictions[row['id']]}
                for row in rows if predictions[row['id']] != row['target']
            ]

    # Reload once and confirm the first diagnostic batch still matches the tested weights.
    del model
    gc.collect()
    torch.cuda.empty_cache()
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, local_files_only=True).to('cuda')
    selected = cases[:batch_size]
    restored, _, _ = predict(model, selected, 'RELOAD')
    if restored != {row['id']: diagnostic[row['id']] for row in selected}:
        raise AssertionError('Checkpoint reload changed FP32 predictions')

    # Return the measurements without touching the checkpoint or the serving pointer.
    return {'run_path': str(directory), 'checkpoint': str(checkpoint), 'config': cfg,
            'base_revision': cfg['base']['revision'], 'completed_steps': history[-1]['step'],
            'validation_before': before, 'validation_after': after,
            'diagnostic': evaluate(cases, diagnostic), 'diagnostic_text': score_text_split(cases, diagnostic),
            'rules_baseline': evaluate(cases, {row['id']: transliterate(row['input']) for row in cases}),
            'generation_cap_hits': capped, 'diagnostic_retries': retried,
            'mixed_comparison': {key: value for key, value in mixed.items() if key != 'held_out_tokens'},
            'held_out_tests': scores, 'release_probe_failures': failures, 'conversion_checks': structural_checks,
            'loaded_tensors_exact': tensor_count, 'checkpoint_reload': 'passed-FP32-first-batch',
            'inference_precision': 'float32', 'evaluation_seconds': time.monotonic() - started}


# Compare weight mixtures in memory and reserve the frozen suites for the selected candidate.
def interpolate(active, adapted, convert_model_texts):
    require_modal()
    from statistics import median

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    from armtype.evaluation.diagnostic import mixed_comparison, score_mixed_comparison
    from armtype.evaluation.metrics import evaluate

    # Use the continuation's audited validation and held-out data and check its lineage.
    started = time.perf_counter()
    root = Path("/workspace")
    cfg = json.loads((root / "runs" / f"byt5-{adapted.name}" / "config.json").read_text(encoding="utf-8"))
    settings = [json.loads((path / "armtype_config.json").read_text(encoding="utf-8"))
                for path in (active, adapted)]
    prefix = settings[0]["prefix"]
    if cfg["initial_checkpoint"] != active.name or prefix != cfg["prefix"] or prefix != settings[1]["prefix"]:
        raise ValueError("The checkpoints are not from the same ArmType continuation")
    data, _ = read_data(cfg)
    cases, previous, held_out, _ = mixed_comparison(root)

    # Load compatible weights on one GPU and check shared generation inputs and buffers.
    load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(active, local_files_only=True)
    other = AutoTokenizer.from_pretrained(adapted, local_files_only=True)
    if tokenizer.get_vocab() != other.get_vocab() or tokenizer.special_tokens_map != other.special_tokens_map:
        raise ValueError("Checkpoint tokenizers differ")
    model = AutoModelForSeq2SeqLM.from_pretrained(active, local_files_only=True).to("cuda").eval()
    continuation = AutoModelForSeq2SeqLM.from_pretrained(adapted, local_files_only=True).to("cuda").eval()
    parameters = dict(model.named_parameters())
    tuned = dict(continuation.named_parameters())
    buffers = dict(model.named_buffers())
    tuned_buffers = dict(continuation.named_buffers())
    if (parameters.keys() != tuned.keys()
            or any((p.shape, p.dtype) != (tuned[k].shape, tuned[k].dtype) for k, p in parameters.items())
            or buffers.keys() != tuned_buffers.keys()
            or any(not torch.equal(value, tuned_buffers[k]) for k, value in buffers.items())):
        raise ValueError("Checkpoint parameters or buffers differ in structure")
    original = {name: parameter.detach().clone() for name, parameter in parameters.items()}
    torch.cuda.synchronize()
    load_ms = round((time.perf_counter() - load_started) * 1000, 1)

    # Recreate each ratio from the originals to avoid accumulating floating-point updates.
    @torch.inference_mode()
    def set_ratio(ratio):
        for name, parameter in parameters.items():
            parameter.copy_(torch.lerp(original[name], tuned[name], ratio) if ratio not in (0, 1)
                            else original[name] if ratio == 0 else tuned[name])

    # Route every prediction through the normal converter with the production generation limit.
    def predict(rows):
        outputs = convert_model_texts([row["input"] for row in rows], tokenizer, model, prefix)
        predictions = {row["id"]: result["text"] for row, result in zip(rows, outputs, strict=True)}
        return predictions, outputs

    # Record the first inference separately from model loading and the later warmed measurements.
    probe = data["evaluation"]["contextual-test"][:1]
    stamp = time.perf_counter()
    predict(probe)
    torch.cuda.synchronize()
    first_inference_ms = round((time.perf_counter() - stamp) * 1000, 1)

    # Select only by development data, with ambiguous-word and English handling as constraints.
    trials = {}
    for ratio in (0.0, 0.25, 0.5, 0.75, 1.0):
        set_ratio(ratio)
        predictions, _ = predict(data["validation"])
        trials[ratio] = {**score_text_split(data["validation"], predictions),
                         "context": contextual_scores(data["contextual_validation"], predictions)["raw"]}
        print("VALIDATION " + json.dumps({"ratio": ratio, **trials[ratio]}), flush=True)
    baseline = trials[0.0]["context"]
    eligible = [ratio for ratio in (0.25, 0.5, 0.75)
                if all(trials[ratio]["context"][name]["correct"] >= score["correct"]
                       for name, score in baseline.items())]
    choices = eligible or [0.25, 0.5, 0.75]
    selected = min(choices, key=lambda ratio: (trials[ratio]["strict"]["cer"],
                                               trials[ratio]["normalized"]["cer"], ratio))

    # Exercise long single lines through generation and compare against the serving checkpoint.
    long_inputs = (
        "aysor aravotyan es gnum em ashxatanqi, heto petq e handipem im ynkernerin u voroshenq te inchpes enq ancelu hajord shabatva gorcery, vor amen inch jamanakin patrast lini",
        "ete vaghy lav or lini, menq kgnanq Ashtarak, ayntex khandipenq mer ynkernerin u heto bolorov kveradarnanq tun, vor erekoyan miacnenq meeting-y u qnnarkenq mer nor naxagci mnacac bolor harcery",
        "yerb ashxatanqs avartem, kez kuxarkem fayly, vor du karoxanas kardal bolor nyutery u stugel te inch e pakasum, heto mi qani tox grir vor haskanam inch petq e poxem aysor",
    )
    long_rows = [{"id": str(index), "input": value} for index, value in enumerate(long_inputs)]

    # Compare the active and selected checkpoints on unmodified held-out data only after selection.
    comparison = {}
    for label, ratio in (("active", 0.0), ("selected", selected)):
        set_ratio(ratio)
        diagnostic, outputs = predict(cases)
        mixed = score_mixed_comparison(cases, diagnostic, previous, held_out)
        result = {"diagnostic": score_text_split(cases, diagnostic),
                  "diagnostic_categories": evaluate(cases, diagnostic),
                  "mixed": {key: value for key, value in mixed.items() if key != "held_out_tokens"},
                  "diagnostic_cap_hits": sum(item["truncated"] for item in outputs)}
        for name, rows in data["evaluation"].items():
            predictions, outputs = predict(rows)
            result[name] = {"examples": len(rows), **score_text_split(rows, predictions),
                            "cap_hits": sum(item["truncated"] for item in outputs)}
            if name == "contextual-test":
                result[name]["context"] = contextual_scores(rows, predictions)
        _, outputs = predict(long_rows)
        result["long"] = [{"input_words": len(row["input"].split()), **item}
                          for row, item in zip(long_rows, outputs, strict=True)]
        rows = data["evaluation"]["contextual-test"][:4]
        predict(rows[:1])
        samples = []
        for row in rows:
            torch.cuda.synchronize()
            stamp = time.perf_counter()
            predict([row])
            torch.cuda.synchronize()
            samples.append(round((time.perf_counter() - stamp) * 1000, 1))
        result["warm_ms"] = {"samples": samples, "median": median(samples)}
        comparison[label] = result
        print(f"FINISHED {label} alpha={ratio}", flush=True)

    # Return the audit data without modifying the remote checkpoint or the deployment.
    return {"validation_examples": len(data["validation"]), "validation": trials,
            "selected_ratio": selected, "passed_development_context_gate": selected in eligible,
            "comparison": comparison, "gpu": torch.cuda.get_device_name(0),
            "two_checkpoint_load_ms": load_ms, "first_active_inference_ms": first_inference_ms,
            "job_seconds": time.perf_counter() - started}

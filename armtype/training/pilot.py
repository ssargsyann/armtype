"""A bounded, reproducible ByT5 fine-tuning experiment running only on Modal."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import time

from armtype.paths import require_modal


# Read the training settings passed into the container so each run uses its declared parameters.
def configuration():
    return json.loads(os.environ['ARMTYPE_TRAINING_CONFIG'])


# Write run metadata as UTF-8 so settings and Armenian text are readable after the job ends.
def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


# Cache a specific model revision on Modal so GPU jobs can load the same base weights.
def cache_base():
    require_modal()
    from huggingface_hub import HfApi, snapshot_download
    # Load the declared settings for this remote run.
    cfg = configuration()
    # Resolve a model revision and prefer safetensors so the cached artifact is reproducible.
    info = HfApi().model_info(cfg['model'])
    revision = info.sha
    names = {f.rfilename for f in info.siblings}
    patterns = ['config.json', 'generation_config.json', 'tokenizer_config.json',
                'special_tokens_map.json', 'added_tokens.json', 'tokenizer.json']
    if 'model.safetensors' in names:
        patterns.append('model.safetensors')
    elif 'model.safetensors.index.json' in names:
        patterns.extend(['model.safetensors.index.json', 'model-*.safetensors'])
    else:
        patterns.append('pytorch_model.bin')
    print(f'Caching {cfg["model"]} revision {revision} on remote CPU', flush=True)
    # Download only the required files and retain a Volume path usable by other jobs.
    snapshot = snapshot_download(cfg['model'], revision=revision, allow_patterns=patterns,
                                 max_workers=4)
    snapshot = str(Path('/workspace') / Path(snapshot).resolve().relative_to(Path('/workspace').resolve()))
    result = {'model': cfg['model'], 'revision': revision, 'snapshot': snapshot,
              'files': sorted(p.name for p in Path(snapshot).iterdir()),
              'cached_at_utc': datetime.now(timezone.utc).isoformat()}
    write_json(Path('/workspace/models/base/byt5-small/revision.json'), result)
    return result


# Verify the declared split contents and reject overlap before training reads them.
def read_data(cfg):
    from armtype.data.sources import sha256
    from armtype.data.benchmark import build_cases
    from armtype.data.prepare import normalized
    # Check the declared splits against the manifest before using them in training.
    directory = Path('/workspace/data/splits') / cfg['dataset']
    if (directory / 'DO_NOT_TRAIN.txt').exists():
        raise ValueError('Dataset is superseded')
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if cfg['dataset'] == 'pilot-v4':
        from armtype.data.prepare import verify_mixed_dataset

        datasets, checks = verify_mixed_dataset(Path('/workspace'), directory, manifest)
        if checks['status'] != 'passed':
            raise ValueError('Dataset leakage checks failed')
        # Add the optional natural replay set only for the separate continuation profile.
        if 'natural_dataset' in cfg:
            data, manifest = natural_data(cfg, datasets, manifest)
            if cfg.get('contextual_experiment'):
                from armtype.data.prepare import attach_contextual

                return attach_contextual(data, manifest, datasets)
            return data, manifest
        return {key: datasets[key] for key in ('train', 'validation')}, manifest
    datasets = {}
    for split in ('train', 'validation'):
        path = directory / f'{split}.jsonl'
        if sha256(path) != manifest['files'][split]['sha256']:
            raise ValueError(f'{split} checksum mismatch')
        datasets[split] = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        if len(datasets[split]) != manifest['splits'][split]['rows']:
            raise ValueError('Dataset count mismatch')
    # Check the diagnostic fixtures and source groups for overlap with training.
    blocked = {normalized(c[k]) for c in build_cases() for k in ('input', 'target')}
    for row in datasets['train']:
        if normalized(row['input']) in blocked or normalized(row['target']) in blocked:
            raise ValueError('Diagnostic data in training')
    for field in ('group_id', 'anchor_id'):
        if {r[field] for r in datasets['train']} & {r[field] for r in datasets['validation']}:
            raise ValueError(f'Train/validation {field} overlap')
    # The synthetic test file is deliberately not read in this exploratory run.
    return datasets, manifest


# Build the natural experiment from checked snapshots and a stratified pilot replay sample.
def natural_data(cfg, pilot, pilot_manifest):
    from collections import Counter

    from armtype.data.prepare import normalized, sha256
    from armtype.evaluation.diagnostic import mixed_comparison

    # Verify both chat versions before separating optimization inputs from evaluation cases.
    root = Path('/workspace')
    sources = {}
    files = {f'pilot-v4/{name}': info for name, info in pilot_manifest['files'].items()}
    for version in ('chat-natural-v1', cfg['natural_dataset']):
        directory = root / 'data/splits' / version
        manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
        for split in ('train', 'test'):
            path = directory / f'{split}.jsonl'
            stored = manifest['files'][path.name]
            expected = stored['sha256'] if isinstance(stored, dict) else stored
            if sha256(path) != expected:
                raise ValueError(f'{version}/{split} checksum mismatch')
            rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
            if any(row['split'] != split for row in rows):
                raise ValueError(f'{version}/{split} contains another split')
            sources[f'{version}/{split}'] = rows
            files[f'{version}/{path.name}'] = {'sha256': expected}

    # Pin the 100-case test to the baseline snapshot and retain the verified 13-case test.
    version = cfg['natural_dataset']
    train = sources[f'{version}/train']
    test = sources[f'{version}/test']
    old_test = sources['chat-natural-v1/test']
    if (len(train), len(test), len(old_test), len(pilot['test'])) != (169, 100, 13, 705):
        raise ValueError('Unexpected natural or pilot split counts')
    if (files[f'{version}/test.jsonl']['sha256'] != cfg['natural_test_sha256']
            or any(row['needs_review'] for row in train + test)
            or {row['group_id'] for row in train} & {row['group_id'] for row in test}):
        raise ValueError('Unexpected natural test snapshot or chat group overlap')

    # Check exact input and target separation against every published reference before GPU updates.
    diagnostic, _, held_out, _ = mixed_comparison(root)
    references = {f'pilot-v4/{k}': v for k, v in pilot.items()}
    references.update({name: rows for name, rows in sources.items() if name != f'{version}/train'})
    references.update({'diagnostic_200': diagnostic, 'held_out_22': held_out})
    for field in ('input', 'target'):
        keys = {normalized(row[field]) for row in train}
        if len(keys) != len(train) or '' in keys:
            raise ValueError(f'Duplicate or empty natural train {field}')
        for name, rows in references.items():
            if keys & {normalized(row[field]) for row in rows}:
                raise ValueError(f'Natural train {field} overlaps {name}')

    # Sample each pilot train category in proportion to its original size.
    rng = random.Random(cfg['seed'])
    population = pilot['train']
    counts = Counter(row['category'] for row in population)
    size = cfg['replay_examples']
    quotas = {name: size * count // len(population) for name, count in counts.items()}
    ordered = sorted(counts, key=lambda key: (-(size * counts[key] % len(population)), key))
    for name in ordered[:size - sum(quotas.values())]:
        quotas[name] += 1
    replay = [row for category, count in sorted(quotas.items())
              for row in rng.sample([r for r in population if r['category'] == category], count)]
    if len(replay) != size:
        raise ValueError('Replay sample count changed')

    # Record the exact replay selection so recovery cannot change its training examples.
    replay_ids = [row['id'] for row in replay]
    files['replay-selection'] = {'sha256': hashlib.sha256('\n'.join(replay_ids).encode('utf-8')).hexdigest()}
    evaluation = {'chat-natural-v2': test, 'chat-natural-v1': old_test, 'pilot-v4-test': pilot['test']}
    manifest = {'files': files, 'natural_train': len(train), 'replay_by_category': quotas}
    return {'train': train + replay, 'validation': pilot['validation'], 'evaluation': evaluation}, manifest


# Score a single evaluation split using the same strict and normalized edit metrics as the baseline.
def score_text_split(rows, predictions):
    import re

    from armtype.data.prepare import normalized
    from armtype.evaluation.metrics import alignment

    # Aggregate raw and normalized exact matches and edit counts across the full split.
    result = {}
    for name, normalize in (('strict', str), ('normalized', normalized)):
        pairs = [(normalize(row['target']), normalize(predictions[row['id']])) for row in rows]
        character_errors = sum(alignment(a, b)[0] for a, b in pairs)
        word_errors = sum(alignment(a.split(), b.split())[0] for a, b in pairs)
        characters = sum(len(a) for a, _ in pairs)
        words = sum(len(a.split()) for a, _ in pairs)
        result[name] = {'exact': sum(a == b for a, b in pairs),
                        'cer': character_errors / characters, 'wer': word_errors / words,
                        'character_errors': character_errors, 'word_errors': word_errors}

    # Count each annotated English span at exact case-sensitive Latin word boundaries.
    # Use the original five candidate phrases for the older chat set, which stores no offsets.
    legacy_terms = ('Microsoft Teams', 'SQL Server Windows NT - 64 Bit', 'data', 'real', 'git pull')
    spans = kept = 0
    for row in rows:
        terms = [span['text'] for span in row.get('protected_spans', ())]
        if 'protected_spans' not in row:
            terms = []
            for term in legacy_terms:
                pattern = r'(?<![A-Za-z0-9_])' + re.escape(term) + r'(?![A-Za-z0-9_])'
                if re.search(pattern, row['input']) and re.search(pattern, row['target']):
                    terms.append(term)
        for term in terms:
            pattern = r'(?<![A-Za-z0-9_])' + re.escape(term) + r'(?![A-Za-z0-9_])'
            spans += 1
            kept += bool(re.search(pattern, predictions[row['id']]))
    if spans:
        result['protected_english'] = {'kept': kept, 'total': spans}
    return result


# Fine-tune ByT5 on Modal and select the checkpoint with the lowest validation CER.
def run(commit, *, settings=None):
    require_modal()
    import gc

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, set_seed

    from armtype.data.benchmark import build_cases
    from armtype.evaluation.metrics import alignment, evaluate
    from armtype.transliteration.rules import transliterate

    # Validate the remote settings and inputs so a resumed run cannot silently change them.
    cfg = configuration() if settings is None else settings
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA with BF16 is required for this pilot')
    if not 0 < cfg['warmup_steps'] < cfg['max_steps']:
        raise ValueError('Warmup must be shorter than the training run')
    interval = cfg['validation_interval']
    if interval <= 0 or cfg['steps_per_call'] <= 0 or cfg['steps_per_call'] % interval:
        raise ValueError('Each call must be bounded by a positive multiple of the validation interval')
    data, manifest = read_data(cfg)
    model_root = Path('/workspace/models/armtype-byt5')
    initial = model_root / cfg['initial_checkpoint']
    checkpoint = model_root / cfg['run_id']
    directory = Path('/workspace/runs') / f"byt5-{cfg['run_id']}"
    recovery = directory / 'recovery.pt'
    metrics_path = directory / 'training-metrics.json'
    base = json.loads(Path('/workspace/models/base/byt5-small/revision.json').read_text(encoding='utf-8'))
    initial_config = json.loads((initial / 'armtype_config.json').read_text(encoding='utf-8'))
    if (base['model'] != cfg['model'] or initial_config['base_revision'] != base['revision']
            or initial_config['prefix'] != cfg['prefix']):
        raise ValueError('The warm-start checkpoint does not match the configured base model or prefix')
    # EvaluatePilot also consumes this config and needs a stable base cache path.
    base['snapshot'] = str(Path('/workspace/cache/huggingface/hub')
                           / ('models--' + cfg['model'].replace('/', '--'))
                           / 'snapshots' / base['revision'])
    run_config = {**cfg, 'base': base, 'dataset_files': manifest['files'],
                  'training_code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    config_path = directory / 'config.json'
    # Reuse completed reports after code-only changes, and require an exact match for recovery.
    if config_path.exists():
        saved_config = json.loads(config_path.read_text(encoding='utf-8'))
        if metrics_path.exists():
            old_settings = {key: value for key, value in saved_config.items() if key != 'training_code_sha256'}
            new_settings = {key: value for key, value in run_config.items() if key != 'training_code_sha256'}
            if old_settings == new_settings:
                return json.loads(metrics_path.read_text(encoding='utf-8'))
        if saved_config != run_config:
            raise ValueError('Existing run has a different configuration, dataset or code')
    else:
        write_json(config_path, run_config)

    # Reconstruct the model once, then restore exact training state when this run already exists.
    started = time.monotonic()
    set_seed(cfg['seed'])
    tokenizer = AutoTokenizer.from_pretrained(initial, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(initial, local_files_only=True).to('cuda')
    model.config.use_cache = False
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'],
                                  weight_decay=cfg['weight_decay'])
    indices = list(range(len(data['train'])))
    pointer = completed = 0
    rng = random.Random(cfg['seed'])
    rng.shuffle(indices)
    before = None
    history, evaluations = [], []
    best = None
    train_seconds = 0.0
    if recovery.exists():
        state = torch.load(recovery, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        indices, pointer, completed = state['indices'], state['pointer'], state['step']
        before, history, evaluations, best = [state[key] for key in
                                             ('before', 'history', 'evaluations', 'best')]
        train_seconds = state['training_seconds']
        rng.setstate(state['shuffle_rng'])
        torch.set_rng_state(state['cpu_rng'])
        torch.cuda.set_rng_state(state['cuda_rng'])
        del state
        print(f'RESUMED optimizer and data order at step {completed}', flush=True)
    resumed_from = completed
    torch.cuda.reset_peak_memory_stats()

    # Pad the inputs and mask target padding so updates measure only actual target bytes.
    def batch(rows):
        inputs = tokenizer([cfg['prefix'] + row['input'] for row in rows],
                           padding=True, return_tensors='pt')
        targets = tokenizer(text_target=[row['target'] for row in rows],
                            padding=True, return_tensors='pt')
        if (inputs.input_ids.shape[1] > cfg['max_source_tokens']
                or targets.input_ids.shape[1] > cfg['max_target_tokens']):
            raise ValueError('Batch exceeds configured token bounds')
        inputs['labels'] = targets.input_ids.masked_fill(targets.attention_mask == 0, -100)
        return inputs.to('cuda')

    # Decode in FP32 so checkpoint comparisons use the same stable generation path.
    def predict(rows, label):
        model.eval()
        predictions, cap_hits = {}, 0
        with torch.inference_mode():
            for start in range(0, len(rows), cfg['generation_batch_size']):
                selected = rows[start:start + cfg['generation_batch_size']]
                inputs = tokenizer([cfg['prefix'] + row['input'] for row in selected],
                                   padding=True, return_tensors='pt').to('cuda')
                output = model.generate(**inputs, max_new_tokens=cfg['max_new_tokens'],
                                        num_beams=1, do_sample=False, use_cache=True)
                strings = tokenizer.batch_decode(output, skip_special_tokens=True)
                for row, tokens, string in zip(selected, output, strings, strict=True):
                    predictions[row['id']] = string
                    cap_hits += tokenizer.eos_token_id not in tokens[1:].tolist()
                if start % (cfg['generation_batch_size'] * 20) == 0:
                    print(f'{label} {min(start + len(selected), len(rows))}/{len(rows)}', flush=True)
        return predictions, cap_hits

    # Use every held-out validation row to rank freely generated output by character error.
    def validate(step):
        rows = data['validation']
        predictions, capped = predict(rows, f'VALIDATION-{step}')
        errors = sum(alignment(row['target'], predictions[row['id']])[0] for row in rows)
        characters = sum(len(row['target']) for row in rows)
        exact = sum(row['target'] == predictions[row['id']] for row in rows)
        result = {'step': step, 'examples': len(rows), 'cer': errors / characters,
                  'character_edits': errors, 'reference_characters': characters,
                  'exact': exact, 'sentence_exact': exact / len(rows), 'cap_hits': capped}
        if 'contextual_validation' in data:
            from armtype.evaluation.saved_pilot import contextual_scores

            result['contextual'] = contextual_scores(data['contextual_validation'], predictions)['raw']
        print('VALIDATION ' + json.dumps(result), flush=True)
        return result

    # Establish the warm-start score and check both alphabets survived tokenization.
    if before is None:
        sample = 'նյութերում GitHub em'
        if tokenizer.decode(tokenizer(sample).input_ids, skip_special_tokens=True) != sample:
            raise AssertionError('Tokenizer changed Armenian, English or whitespace')
        before = validate(0)
        write_json(directory / 'validation.json', [before])

    # Continue the seeded batches from the last committed optimizer update.
    stop = min(completed + cfg['steps_per_call'], cfg['max_steps'])
    for step in range(completed + 1, stop + 1):
        tick = time.monotonic()
        model.train()
        warmup = cfg['warmup_steps']
        lr_factor = (step / warmup if step <= warmup
                     else (cfg['max_steps'] - step + 1) / (cfg['max_steps'] - warmup))
        optimizer.param_groups[0]['lr'] = cfg['learning_rate'] * lr_factor
        optimizer.zero_grad(set_to_none=True)
        accumulated = 0.0

        # Accumulate small GPU batches to retain the existing effective batch size.
        for _ in range(cfg['gradient_accumulation']):
            selected = []
            for _ in range(cfg['batch_size']):
                if pointer == len(indices):
                    rng.shuffle(indices)
                    pointer = 0
                selected.append(data['train'][indices[pointer]])
                pointer += 1
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(**batch(selected)).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite train loss at step {step}')
            (loss / cfg['gradient_accumulation']).backward()
            accumulated += float(loss.detach()) / cfg['gradient_accumulation']

        # Clip gradients and track the step so a bad update cannot enter a recovery snapshot.
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm'])
        if not torch.isfinite(norm):
            raise RuntimeError(f'Nonfinite gradients at step {step}')
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        train_seconds += time.monotonic() - tick
        entry = {'step': step, 'loss': accumulated, 'lr': optimizer.param_groups[0]['lr'],
                 'elapsed_seconds': train_seconds}
        history.append(entry)
        if step == 1 or step % 25 == 0:
            print('TRAIN ' + json.dumps(entry), flush=True)

        # Commit a recovery file with model, optimizer and RNG state after each validation.
        if step % interval == 0 or step == cfg['max_steps']:
            measured = validate(step)
            evaluations.append(measured)
            previous = best
            if best is None or measured['cer'] < best['cer']:
                best = measured
                best_weights = directory / f"best-{best['step']}.pt"
                pending_best = best_weights.with_suffix('.tmp')
                torch.save(model.state_dict(), pending_best)
                pending_best.replace(best_weights)
            pending = recovery.with_suffix('.tmp')
            torch.save({'step': step, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'indices': indices, 'pointer': pointer, 'shuffle_rng': rng.getstate(),
                        'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(),
                        'before': before, 'history': history, 'evaluations': evaluations,
                        'best': best, 'training_seconds': train_seconds}, pending)
            pending.replace(recovery)
            write_json(directory / 'history.json', history)
            write_json(directory / 'validation.json', [before, *evaluations])
            commit()
            # Remove only the previous best weights after the next recovery snapshot is durable.
            if previous and previous['step'] != best['step']:
                (directory / f"best-{previous['step']}.pt").unlink(missing_ok=True)
            print(f"COMMITTED step {step}, best step {best['step']}", flush=True)

    # Return after the configured interval so a second invocation can verify real recovery.
    if stop < cfg['max_steps']:
        return {'status': 'paused', 'run_path': str(directory), 'completed_steps': stop,
                'best_validation': best, 'recovery': str(recovery),
                'training_seconds': train_seconds}

    # Export the selected weights under the existing checkpoint layout for EvaluatePilot.
    del optimizer
    model.load_state_dict(torch.load(directory / f"best-{best['step']}.pt",
                                     map_location='cpu', weights_only=True), strict=True)
    model.save_pretrained(checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)
    write_json(checkpoint / 'armtype_config.json',
               {**cfg, 'base_revision': base['revision'], 'completed_steps': stop,
                'selected_step': best['step'], 'recovery': str(recovery)})

    # Compare the selected model and the frozen rules on exactly the same 200 cases.
    cases = build_cases()
    predictions, capped = predict(cases, 'DIAGNOSTIC')
    scores = evaluate(cases, predictions)
    # Compare against the immutable ByT5 run as well as the fixed rule baseline.
    mixed_report = None
    if cfg['dataset'] == 'pilot-v4':
        from armtype.evaluation.diagnostic import mixed_comparison, score_mixed_comparison

        frozen_cases, previous, held_out, _ = mixed_comparison(Path('/workspace'))
        mixed_report = {'previous_200': evaluate(frozen_cases, previous),
                        **score_mixed_comparison(frozen_cases, predictions, previous, held_out)}
    baseline = evaluate(cases, {case['id']: transliterate(case['input']) for case in cases})
    with (directory / 'diagnostic-predictions.jsonl').open('w', encoding='utf-8') as stream:
        for case in cases:
            stream.write(json.dumps({**case, 'prediction': predictions[case['id']]},
                                    ensure_ascii=False) + '\n')

    # Prove that the exported checkpoint produces the same results after loading from disk.
    peak = torch.cuda.max_memory_allocated() / 1024**3
    del model
    gc.collect()
    torch.cuda.empty_cache()
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, local_files_only=True).to('cuda')
    reload_cases = cases[:cfg['generation_batch_size']]
    restored, _ = predict(reload_cases, 'RELOAD')
    if restored != {case['id']: predictions[case['id']] for case in reload_cases}:
        write_json(directory / 'reload-mismatch.json', {'after': restored,
                   'before': {case['id']: predictions[case['id']] for case in reload_cases}})
        commit()
        raise AssertionError('Checkpoint reload changed FP32 predictions')

    # Publish only the verified selected model and retain both validation and diagnostic reports.
    samples = [{key: case[key] for key in ('id', 'input', 'target')}
               | {'prediction': predictions[case['id']]}
               for case in cases if case['id'] in {
                   'ordinary-001', 'ambiguity-001', 'ambiguity-026', 'mixed-001', 'english-001'}]
    result = {'status': 'completed', 'run_path': str(directory), 'checkpoint': str(checkpoint),
              'recovery': str(recovery), 'resumed_from_step': resumed_from,
              'config': cfg, 'base_revision': base['revision'],
              'validation_before': before, 'validation_selected': best,
              'validation_history': evaluations, 'completed_steps': stop,
              'seen_training_examples': stop * cfg['batch_size'] * cfg['gradient_accumulation'],
              'diagnostic': scores, 'rules_baseline': baseline, 'mixed_comparison': mixed_report,
              'generation_cap_hits': capped, 'checkpoint_reload': 'passed-FP32-first-batch',
              'samples': samples, 'inference_precision': 'float32',
              'training_seconds': train_seconds, 'final_call_seconds': time.monotonic() - started,
              'final_call_peak_memory_gib': peak, 'gpu': torch.cuda.get_device_name(0),
              'torch': str(torch.__version__)}
    # Evaluate the selected checkpoint on untouched test sets only after validation selection.
    if 'evaluation' in data:
        result['natural_training'] = {'natural_examples': manifest['natural_train'],
                                      'replay_by_category': manifest['replay_by_category']}
        # Include diagnostic WER alongside the existing category-specific CER and token scores.
        result['diagnostic_text'] = score_text_split(cases, predictions)
        result['held_out_tests'] = {}
        for name, rows in data['evaluation'].items():
            test_predictions, cap_hits = predict(rows, name.upper())
            result['held_out_tests'][name] = {'examples': len(rows), 'cap_hits': cap_hits,
                                              **score_text_split(rows, test_predictions)}
            if name == 'contextual-test':
                from armtype.evaluation.saved_pilot import contextual_scores

                result['contextual'] = {'split_counts': manifest['contextual_counts'],
                                        'candidate': contextual_scores(rows, test_predictions)}
            with (directory / f'{name}-predictions.jsonl').open('w', encoding='utf-8') as stream:
                for row in rows:
                    stream.write(json.dumps({**row, 'prediction': test_predictions[row['id']]},
                                            ensure_ascii=False) + '\n')

    # Compare the warm-start checkpoint on the exact same contexts and frozen guard sets.
    if cfg.get('contextual_experiment'):
        from armtype.evaluation.saved_pilot import contextual_scores
        from armtype.evaluation.diagnostic import mixed_comparison, score_mixed_comparison

        rows = data['evaluation']['contextual-test']

        # Time the same warmed, single-sentence requests for both checkpoints.
        def warm_ms():
            predict(rows[:1], 'WARMUP')
            samples = []
            for row in rows[:4]:
                torch.cuda.synchronize()
                stamp = time.perf_counter()
                predict([row], 'TIMING')
                torch.cuda.synchronize()
                samples.append(round((time.perf_counter() - stamp) * 1000, 1))
            return samples

        result['contextual']['candidate_warm_ms'] = warm_ms()
        del model
        gc.collect()
        torch.cuda.empty_cache()
        model = AutoModelForSeq2SeqLM.from_pretrained(initial, local_files_only=True).to('cuda')
        old_context, _ = predict(rows, 'PILOT-V4-CONTEXT')
        result['contextual']['baseline'] = contextual_scores(rows, old_context)
        result['contextual']['baseline_warm_ms'] = warm_ms()
        old_diagnostic, _ = predict(cases, 'PILOT-V4-DIAGNOSTIC')
        frozen_cases, previous, held_out, _ = mixed_comparison(Path('/workspace'))
        old_pilot, cap_hits = predict(data['evaluation']['pilot-v4-test'], 'PILOT-V4-FROZEN-TEST')
        result['contextual']['baseline_frozen'] = {
            'diagnostic': score_text_split(cases, old_diagnostic),
            'mixed': {k: v for k, v in score_mixed_comparison(frozen_cases, old_diagnostic, previous, held_out).items()
                      if k != 'held_out_tokens'},
            'pilot_test': {**score_text_split(data['evaluation']['pilot-v4-test'], old_pilot), 'cap_hits': cap_hits},
        }

    write_json(metrics_path, result)
    if cfg.get('publish_latest', True):
        write_json(model_root / 'latest.json', {'checkpoint': str(checkpoint), 'metrics': str(metrics_path)})
    commit()
    return result

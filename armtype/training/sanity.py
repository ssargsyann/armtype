"""Controlled memorization test on 32 train anchors; not held-out evaluation."""
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import random
import time
from uuid import uuid4

from armtype.paths import require_modal
from armtype.training.pilot import configuration, read_data, write_json


# Fit a small fixed training sample to verify that the model learns the intended input-to-output mapping.
def run(commit):
    require_modal()
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, set_seed
    from armtype.evaluation.metrics import alignment

    # Read the pilot settings and use the verified checkpoint so the test matches the training setup.
    cfg = configuration()
    set_seed(cfg['seed'])
    data, manifest = read_data(cfg)
    pointer = json.loads(Path('/workspace/models/armtype-byt5/latest.json').read_text(encoding='utf-8'))
    initial = Path(pointer['checkpoint'])
    tokenizer = AutoTokenizer.from_pretrained(initial, local_files_only=True)
    rng = random.Random(cfg['seed'])
    # Shuffle deterministically and pick distinct anchors to test all three input categories.
    pool = list(data['train'])
    rng.shuffle(pool)
    selected, seen = [], set()
    for category, limit in (('corpus', 12), ('synthetic-mixed', 12), ('synthetic-english', 8)):
        chosen = []
        for row in pool:
            if row['category'] != category or row['anchor_id'] in seen:
                continue
            if len(tokenizer(row['target']).input_ids) > 160:
                continue
            seen.add(row['anchor_id'])
            chosen.append(row)
            if len(chosen) == limit:
                break
        if len(chosen) != limit:
            raise ValueError('Insufficient distinct short train anchors')
        selected.extend(chosen)
    assert len(selected) == len(seen) == 32
    assert all(row['split'] == 'train' for row in selected)
    # Keep this small experiment in separate run and model folders so it cannot replace the general pilot.
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:8]
    directory = Path('/workspace/runs') / f'overfit32-{run_id}'
    checkpoint = Path('/workspace/models/armtype-sanity') / run_id
    directory.mkdir(parents=True)
    settings = {'seed': cfg['seed'], 'initial_checkpoint': str(initial), 'dataset': cfg['dataset'],
                'train_sha256': manifest['files']['train']['sha256'], 'examples': 32,
                'microbatch': 4, 'gradient_accumulation': 2, 'max_steps': 600,
                'learning_rate': 0.0003, 'dropout': 0.0, 'weight_decay': 0.0,
                'check_every': 100, 'stop_exact': 0.95, 'max_new_tokens': 192,
                'train_precision': 'BF16 autocast', 'inference_precision': 'FP32',
                'purpose': 'Training-set memorization and input-conditioning sanity test only',
                'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(directory / 'config.json', settings)
    with (directory / 'selected-train.jsonl').open('w', encoding='utf-8') as stream:
        for row in selected:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    # Disable dropout for the memorization test so repeated examples can be learned exactly.
    model = AutoModelForSeq2SeqLM.from_pretrained(initial, local_files_only=True).to('cuda')
    model.config.use_cache = False
    model.config.dropout_rate = settings['dropout']
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = settings['dropout']
        if hasattr(module, 'dropout') and isinstance(module.dropout, float):
            module.dropout = settings['dropout']

    # Mask padded target tokens so the memorization loss measures real text.
    def batch(rows):
        encoded = tokenizer([cfg['prefix'] + row['input'] for row in rows], padding=True, return_tensors='pt').to('cuda')
        labels = tokenizer(text_target=[row['target'] for row in rows], padding=True, return_tensors='pt').to('cuda')
        ids = labels.input_ids.clone()
        ids[labels.attention_mask == 0] = -100
        assert int((ids != -100).sum()) == int(labels.attention_mask.sum())
        encoded['labels'] = ids
        return encoded

    # Decode without teacher forcing so the check measures complete responses.
    def generate(rows):
        model.eval()
        outputs, caps = [], 0
        with torch.inference_mode():
            for start in range(0, len(rows), 8):
                group = rows[start:start+8]
                encoded = tokenizer([cfg['prefix'] + row['input'] for row in group], padding=True, return_tensors='pt').to('cuda')
                tokens = model.generate(**encoded, max_new_tokens=settings['max_new_tokens'],
                                        num_beams=1, do_sample=False, use_cache=True)
                outputs.extend(tokenizer.batch_decode(tokens, skip_special_tokens=True))
                caps += sum(tokenizer.eos_token_id not in row[1:].tolist() for row in tokens)
        return outputs, caps

    # Compare exact matches and character errors before and after memorization.
    def score(rows, outputs):
        # Aggregate errors per group so Armenian, mixed and English cases can be checked separately.
        def group_score(pairs):
            chars = sum(len(row['target']) for row, _ in pairs)
            edits = sum(alignment(row['target'], pred)[0] for row, pred in pairs)
            exact = sum(row['target'] == pred for row, pred in pairs)
            return {'examples': len(pairs), 'correct': exact, 'exact': exact / len(pairs),
                    'cer': edits / chars, 'edits': edits, 'reference_characters': chars}
        pairs = list(zip(rows, outputs, strict=True))
        return {'overall': group_score(pairs), 'by_category': {
            category: group_score([(r, p) for r, p in pairs if r['category'] == category])
            for category in sorted({r['category'] for r in rows})}}

    # Measure initial predictions to establish how much the small-sample fit changes them.
    started = time.monotonic()
    original, _ = generate(selected)
    before = score(selected, original)
    print('BEFORE ' + json.dumps(before), flush=True)
    # Use the recorded optimizer and batch settings so the report reflects the actual run.
    learning_rate = settings['learning_rate']
    microbatch = settings['microbatch']
    accumulation = settings['gradient_accumulation']
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=settings['weight_decay'])
    history, indices, position = [], list(range(32)), 0
    rng.shuffle(indices)
    torch.cuda.reset_peak_memory_stats()
    # Limit training updates and accumulate microbatches so the sanity run stays bounded.
    for step in range(1, settings['max_steps'] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for group in optimizer.param_groups:
            group['lr'] = learning_rate * min(1.0, step / 10)
        for _ in range(accumulation):
            if position == len(indices):
                rng.shuffle(indices)
                position = 0
            rows = [selected[i] for i in indices[position:position + microbatch]]
            position += len(rows)
            encoded = batch(rows)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(**encoded).loss
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite sanity loss')
            (loss / accumulation).backward()
            loss_sum += float(loss.detach()) / accumulation
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(norm):
            raise RuntimeError('Nonfinite sanity gradients')
        optimizer.step()
        if step == 1 or step % 25 == 0:
            print('TRAIN ' + json.dumps({'step': step, 'loss': loss_sum}), flush=True)
        # Decode at fixed intervals and stop once the predefined memorization threshold is reached.
        if step % settings['check_every'] == 0 or step == settings['max_steps']:
            outputs, caps = generate(selected)
            scores = score(selected, outputs)
            entry = {'step': step, 'loss': loss_sum, 'scores': scores, 'cap_hits': caps,
                     'elapsed_seconds': time.monotonic() - started}
            history.append(entry)
            write_json(directory / 'history.json', history)
            print('CHECK ' + json.dumps(entry), flush=True)
            commit()
            if scores['overall']['exact'] >= settings['stop_exact']:
                break
    # Reuse final check's outputs; both branches check at the final step.
    after = scores
    # Move known inputs to different positions to check that outputs follow their inputs.
    rotated = [dict(row, input=selected[(i+1) % 32]['input']) for i, row in enumerate(selected)]
    rotated_outputs, _ = generate(rotated)
    rotation_score = score(selected, rotated_outputs)
    # Expected: changing the input to another learned sample changes its output.
    linked = sum(pred == selected[(i+1) % 32]['target'] for i, pred in enumerate(rotated_outputs))
    # Save isolated weights and predictions so the memorization result is inspectable.
    model.save_pretrained(checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)
    write_json(checkpoint / 'sanity_config.json', {**settings, 'completed_steps': step})
    write_json(directory / 'predictions.json', [
        {'id': row['id'], 'input': row['input'], 'target': row['target'], 'before': old, 'after': new}
        for row, old, new in zip(selected, original, outputs, strict=True)])
    commit()
    # Reload the same batch in FP32 to catch checkpoint serialization errors.
    expected = outputs[:8]
    del optimizer, encoded, loss, model
    gc.collect()
    torch.cuda.empty_cache()
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, local_files_only=True).to('cuda')
    restored, _ = generate(selected[:8])
    if restored != expected:
        raise AssertionError('FP32 sanity checkpoint reload differs')
    # Record memorization and input-following results separately for an accurate interpretation.
    result = {'run_path': str(directory), 'checkpoint': str(checkpoint), 'settings': settings,
              'completed_steps': step, 'before': before, 'after': after,
              'rotated_input_score_against_original_targets': rotation_score,
              'rotated_outputs_matching_the_new_input_target': linked,
              'memorization_passed': after['overall']['exact'] >= settings['stop_exact'],
              'input_conditioning_passed': linked >= 30 and rotation_score['overall']['exact'] <= .1,
              'reload': 'passed-8-FP32-cases', 'cap_hits': caps,
              'seconds': time.monotonic() - started,
              'gpu': torch.cuda.get_device_name(0), 'peak_memory_gib': torch.cuda.max_memory_allocated() / 1024**3,
              'samples': [{'input': row['input'], 'target': row['target'], 'prediction': pred}
                          for row, pred in list(zip(selected, outputs))[:3]],
              'limitations': ['Scores are on 32 training examples, not evidence of generalization',
                              'Dropout disabled and no weight decay for this controlled experiment',
                              'Validation, synthetic test and diagnostic were not evaluated or used for updates',
                              'Production checkpoint pointer was not modified; sanity weights remain isolated']}
    write_json(directory / 'metrics.json', result)
    commit()
    return result

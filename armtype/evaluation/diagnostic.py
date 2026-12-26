"""Materialize the diagnostic and baseline reports exclusively on Modal."""

import json
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

from armtype.paths import require_modal
from armtype.data.benchmark import build_cases, canonical_jsonl, manifest, VERSION
from armtype.evaluation.checks import run_checks
from armtype.evaluation.metrics import evaluate
from armtype.transliteration.rules import transliterate, VERSION as RULES_VERSION


# Run the frozen baselines on Modal CPU and store their outputs for later comparisons.
def run(root=Path('/workspace')):
    require_modal()
    # Validate scoring and the frozen fixtures before producing a baseline report.
    checks = run_checks()
    cases = build_cases()
    info = manifest(cases)
    dataset_dir = root / 'data' / 'splits' / VERSION
    dataset_dir.mkdir(parents=True, exist_ok=True)
    payload = canonical_jsonl(cases)
    # Protect the published diagnostic version so prior model comparisons stay valid.
    dataset_file = dataset_dir / 'cases.jsonl'
    if dataset_file.exists() and dataset_file.read_text(encoding='utf-8') != payload:
        raise ValueError('Immutable diagnostic version changed: increment VERSION')
    dataset_file.write_text(payload, encoding='utf-8')
    (dataset_dir / 'manifest.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    # Allocate a unique folder so reruns keep their own evaluation artifacts.
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_dir = root / 'runs' / f'diagnostic-{stamp}-{uuid4().hex[:8]}'
    run_dir.mkdir(parents=True)
    # Record each frozen baseline's metrics and predictions so errors can be inspected.
    scores = {}
    for name, function in ((RULES_VERSION, transliterate), ('identity-control', lambda x: x)):
        predictions = {c['id']: function(c['input']) for c in cases}
        scores[name] = evaluate(cases, predictions)
        with (run_dir / f'{name}-predictions.jsonl').open('w', encoding='utf-8') as stream:
            for case in cases:
                stream.write(json.dumps({**case, 'prediction': predictions[case['id']]}, ensure_ascii=False) + '\n')
    result = {'dataset': info, 'dataset_path': str(dataset_file), 'run_path': str(run_dir),
              'checks': checks, 'scores': scores, 'gpu_used': False,
              'limitation': 'Assistant-authored draft diagnostic, not independent final evaluation'}
    (run_dir / 'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


# Pin the original prediction artifact and the 22 exact token decisions found by the audit.
MIXED_BASELINE_RUN = 'byt5-pilot-v3-1000-v1'
MIXED_MISSES = {
    'mixed-001': 'meeting', 'mixed-004': 'server', 'mixed-005': 'model',
    'mixed-006': 'dataset', 'mixed-010': 'link', 'mixed-013': 'laptop',
    'mixed-017': 'code', 'mixed-018': 'branch', 'mixed-020': 'bug',
    'mixed-022': 'test', 'mixed-023': 'update', 'mixed-024': 'version',
    'mixed-029': 'aram_dev', 'mixed-037': 'button', 'mixed-038': 'folder',
    'mixed-040': 'frontend', 'mixed-041': 'backend', 'mixed-042': 'request',
    'mixed-043': 'response', 'mixed-045': 'sprint', 'mixed-048': 'training',
    'mixed-049': 'meeting',
}


# Align actual output words to the explicitly annotated reference positions.
def mixed_tokens(cases, predictions):
    from armtype.evaluation.metrics import alignment

    found = []
    for case in cases:
        if case['category'] != 'mixed':
            continue
        reference = case['target'].split()
        output = predictions[case['id']].split()
        _, mapping = alignment(reference, output)
        for index in case['protected_token_indices']:
            position = mapping[index]
            found.append({'id': case['id'], 'index': index, 'input': case['input'],
                          'target': case['target'], 'expected': reference[index],
                          'predicted': None if position is None else output[position]})
    return found


# Load the fixed 200 cases and freeze their baseline errors against the original snapshot.
def mixed_comparison(root):
    from armtype.data.sources import sha256

    diagnostic_path = root / 'data/splits/diagnostic-v1/cases.jsonl'
    baseline_path = root / 'runs' / MIXED_BASELINE_RUN / 'diagnostic-predictions.jsonl'
    cases = [json.loads(line) for line in diagnostic_path.read_text(encoding='utf-8').splitlines()]
    baseline_rows = [json.loads(line) for line in baseline_path.read_text(encoding='utf-8').splitlines()]
    if cases != build_cases() or [{k: v for k, v in r.items() if k != 'prediction'} for r in baseline_rows] != cases:
        raise ValueError('Frozen diagnostics and baseline predictions do not match')
    baseline = {row['id']: row['prediction'] for row in baseline_rows}
    tokens = mixed_tokens(cases, baseline)
    held_out = [row for row in tokens if row['expected'] != row['predicted']]
    if len(tokens) != 53 or len(held_out) != 22 or {row['id']: row['expected'] for row in held_out} != MIXED_MISSES:
        raise ValueError('Frozen mixed baseline differs from the 31/53 audit')
    hashes = {'diagnostic_200': sha256(diagnostic_path), 'baseline_predictions': sha256(baseline_path)}
    return cases, baseline, held_out, hashes


# Compare the same 22 missed positions and the remaining 31 previously correct positions.
def score_mixed_comparison(cases, predictions, baseline, held_out):
    old = {(r['id'], r['index']): r for r in mixed_tokens(cases, baseline)}
    new = {(r['id'], r['index']): r for r in mixed_tokens(cases, predictions)}
    retained = sum(r['predicted'] == r['expected'] and new[key]['predicted'] == r['expected']
                   for key, r in old.items())
    outcomes = [{**row, 'new_prediction': new[(row['id'], row['index'])]['predicted']}
                for row in held_out]
    return {'recovered_of_22': sum(r['expected'] == r['new_prediction'] for r in outcomes),
            'retained_of_31': retained, 'total_correct_of_53': sum(
                r['predicted'] == r['expected'] for r in new.values()), 'held_out_tokens': outcomes}

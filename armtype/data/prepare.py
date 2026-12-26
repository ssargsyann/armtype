"""Build a small source-grouped pilot dataset inside the Modal Volume."""

from collections import Counter
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
import unicodedata
from xml.etree import ElementTree
from zipfile import ZipFile

from armtype.data.mixed import mixed_v4_anchors
from armtype.data.romanize import romanize, checks as romanization_checks
from armtype.data.sources import sha256
from armtype.paths import require_modal

# Pin the dataset generation inputs so split files can be reproduced.
VERSION = 'pilot-v4'
SEED = 42
QUOTAS = {'train': 1600, 'validation': 200, 'test': 200}
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'


# Hash text deterministically so groups and examples can have stable identities.
def digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


# Normalize casing and punctuation for duplicate and split overlap checks.
def normalized(text):
    return ' '.join(re.findall(r'[^\W_]+', unicodedata.normalize('NFC', text).casefold()))


# Assign whole source groups reproducibly so one group cannot cross split boundaries.
def split_for(group):
    bucket = int(digest(f'{SEED}:{group}')[:8], 16) % 100
    return 'train' if bucket < 80 else 'validation' if bucket < 90 else 'test'


# Identify the magazine issue so nested author folders stay together.
def issue_group(source_path):
    parts = PurePosixPath(source_path).parts
    issues = [part.lower() for part in parts if re.fullmatch(r'evnmag\d+', part.lower())]
    if len(issues) != 1:
        raise ValueError(f'Cannot determine one magazine issue: {source_path}')
    return f'openslr153:issue:{issues[0]}'


# Read bounded Word document text in memory so archived paths are not written to disk.
def docx_paragraphs(raw):
    """Read only the main document text, without unpacking archive paths."""
    with ZipFile(BytesIO(raw)) as doc:
        with doc.open('word/document.xml') as stream:
            xml = stream.read(10 * 1024 * 1024 + 1)
        if len(xml) > 10 * 1024 * 1024:
            raise ValueError('Document XML exceeds size bound')
    element = ElementTree.fromstring(xml)
    body = element.find(f'{W}body')
    if body is None:
        return []
    return [
        ''.join(t.text or '' for t in p.iter(f'{W}t')) for p in body.iter(f'{W}p')
    ]


# Keep clean Armenian-dominant sentences of usable lengths for generating training pairs.
def clean_candidates(paragraphs):
    for paragraph in paragraphs:
        paragraph = unicodedata.normalize('NFC', paragraph).replace('\u00ad', '').replace('\u200b', '')
        paragraph = paragraph.replace('իրականցրել', 'իրականացրել')
        # Segment and filter sentences so malformed or unsuitable text stays out of the dataset.
        for sentence in re.split(r'(?<=[։.!?])\s+|\n+', paragraph):
            sentence = ' '.join(sentence.split()).strip('—–- ')
            if sentence.count('«') != sentence.count('»'):
                continue
            letters = [c for c in sentence if c.isalpha()]
            armenian = sum('Ա' <= c <= 'Ֆ' or 'ա' <= c <= 'ֆ' or c == 'և' for c in letters)
            if not (4 <= len(sentence.split()) <= 35 and 25 <= len(sentence) <= 220):
                continue
            if len(sentence.encode('utf-8')) > 400 or not letters or armenian / len(letters) < .8:
                continue
            if any(c.isalpha() and not ('Ա' <= c <= 'Ֆ' or 'ա' <= c <= 'ֆ' or c == 'և' or c.isascii()) for c in sentence):
                continue
            if any(unicodedata.category(c).startswith('C') for c in sentence):
                continue
            yield sentence


# Sample unique sentences by magazine issue so split quotas preserve source-group boundaries.
def corpus_anchors(archive, forbidden):
    anchors, seen, documents = [], set(), set()
    counts, audit = Counter(), Counter()
    # Stream archive members so corpus size does not determine peak memory use.
    with tarfile.open(archive, 'r|gz') as corpus:
        for member in corpus:
            if not member.isfile():
                continue
            path = PurePosixPath(member.name)
            if any(part.startswith('._') or part == '.DS_Store' for part in path.parts):
                audit['metadata_files_skipped'] += 1
                continue
            if path.suffix.lower() != '.docx':
                audit['legacy_or_other_files_skipped'] += 1
                continue
            if member.size > 25 * 1024 * 1024:
                audit['oversized_docx_skipped'] += 1
                continue
            try:
                group = issue_group(member.name)
            except ValueError:
                # A separate dated batch has no reliable issue identifier.
                # Leave it out rather than guessing its relation to other issues.
                audit['unknown_issue_documents_skipped'] += 1
                continue
            # Discard duplicate documents before drawing candidates for the split.
            paragraphs = docx_paragraphs(corpus.extractfile(member).read())
            audit['docx_read'] += 1
            document_hash = digest(normalized('\n'.join(paragraphs)))
            if document_hash in documents:
                audit['duplicate_documents_skipped'] += 1
                continue
            documents.add(document_hash)
            # Hold out an entire magazine issue, more conservatively than an article.
            split = split_for(group)
            if counts[split] >= QUOTAS[split]:
                continue
            accepted = 0
            # Check coverage and duplicates before admitting a sentence to its issue's split.
            for index, sentence in enumerate(clean_candidates(paragraphs)):
                key = normalized(sentence)
                if key in forbidden:
                    audit['diagnostic_targets_excluded'] += 1
                    continue
                if key in seen:
                    audit['duplicate_sentences_skipped'] += 1
                    continue
                seen.add(key)
                anchors.append({'target': sentence, 'split': split, 'group_id': group,
                                'source_id': f'{member.name}:sentence-{index}',
                                'document_sha256': document_hash,
                                'source': 'https://www.openslr.org/153/',
                                'license': 'CC BY-SA 4.0', 'category': 'corpus',
                                'review_status': 'automatically-filtered-not-human-reviewed'})
                counts[split] += 1
                accepted += 1
                if accepted >= 30 or counts[split] >= QUOTAS[split]:
                    break
            if all(counts[s] >= QUOTAS[s] for s in QUOTAS):
                break
    if any(counts[s] < QUOTAS[s] for s in QUOTAS):
        raise ValueError(f'Not enough source-grouped sentences: {dict(counts)}; audit={dict(audit)}')
    return anchors, dict(audit)


# Generate spelling variants and screen collisions so each accepted input has a clear target.
def make_rows(anchors, forbidden):
    rows, seen_inputs, seen_targets, audit = [], {}, {}, Counter()
    for anchor in anchors:
        target = anchor['target']
        key = normalized(target)
        if key in forbidden:
            audit['diagnostic_target_skipped'] += 1
            continue
        if key in seen_targets:
            audit['duplicate_anchor_target_skipped'] += 1
            continue
        seen_targets[key] = anchor['split']
        anchor_id = digest(anchor['source_id'] + '\n' + target)
        seed = int(digest(f'{SEED}:{anchor_id}')[:16], 16)
        variants = (0,) if anchor['category'] == 'synthetic-english' else (0, 1)
        # Generate and validate input variants so collisions and overlong text are excluded.
        for variant in variants:
            # Add joined suffix spellings only to the alternate version of new mixed examples.
            text, spans = romanize(target, seed, variant, join_suffix=bool(
                variant and anchor.get('has_armenian_suffix')))
            input_key = normalized(text)
            if input_key in forbidden:
                audit['diagnostic_input_skipped'] += 1
                continue
            if input_key in seen_inputs:
                previous_target, previous_split = seen_inputs[input_key]
                if previous_target != target:
                    audit['conflicting_input_skipped'] += 1
                else:
                    audit['duplicate_variant_skipped'] += 1
                continue
            if max(len(text.encode('utf-8')), len(target.encode('utf-8'))) > 512:
                audit['overlength_variant_skipped'] += 1
                continue
            seen_inputs[input_key] = (target, anchor['split'])
            rows.append({**anchor, 'id': f'{anchor_id[:20]}-v{variant}', 'anchor_id': anchor_id,
                         'input': text, 'protected_spans': spans, 'variant': variant,
                         'version': VERSION})
    return rows, dict(audit)


# Check split separation and copied Latin spans before accepting generated rows.
def validate_rows(rows, forbidden):
    if not rows:
        raise ValueError('Empty dataset')
    # Track split owners so IDs, groups, variants and normalized text cannot leak across splits.
    owners = {kind: {} for kind in ('id', 'group_id', 'anchor_id', 'input', 'target')}
    for row in rows:
        split = row['split']
        if split not in QUOTAS:
            raise ValueError('Unknown split')
        if row['category'] == 'corpus':
            source_path = row['source_id'].rsplit(':sentence-', 1)[0]
            if row['group_id'] != issue_group(source_path):
                raise ValueError('Corpus grouping must use the issue, not an author subfolder')
        for kind, owner in owners.items():
            value = row[kind] if kind not in ('input', 'target') else normalized(row[kind])
            if kind == 'id' and value in owner:
                raise ValueError('Duplicate row ID')
            if value in owner and owner[value] != split:
                raise ValueError(f'Cross-split {kind} leakage')
            owner[value] = split
        if normalized(row['target']) in forbidden or normalized(row['input']) in forbidden:
            raise ValueError('Diagnostic case leaked into pilot data')
        if 'իրականցրել' in row['target'] or row['target'].count('«') != row['target'].count('»'):
            raise ValueError('Known target typo or unbalanced quotes remain')
        if re.search(r'[Ա-Ֆա-ֆև]', row['input']):
            raise ValueError('Armenian characters remain in romanized input')
        # Compare both span substrings to verify that protected Latin text was copied exactly.
        for span in row['protected_spans']:
            a = row['input'][span['input_start']:span['input_end']]
            b = row['target'][span['target_start']:span['target_end']]
            if a != b or a != span['text']:
                raise ValueError('Protected Latin span changed')
    # Confirm each split contains corpus text and both kinds of language-control examples.
    for split in QUOTAS:
        categories = {r['category'] for r in rows if r['split'] == split}
        if categories != {'corpus', 'synthetic-mixed', 'synthetic-english'}:
            raise ValueError(f'Missing training category in {split}')
    return {'status': 'passed', 'invariants': [
        'source-issue-and-template-groups-disjoint', 'issue-key-independent-of-subfolders',
        'anchor-variants-stay-together',
        'normalized-inputs-disjoint', 'normalized-targets-disjoint', 'unique-row-ids',
        'diagnostic-inputs-and-targets-excluded', 'Latin-spans-copied-exactly',
        'no-Armenian-in-input', 'all-three-categories-in-each-split',
    ]}


# Inject known defects to verify the audit rejects broken spans and cross-split rows.
def negative_checks(rows, forbidden):
    # Deliberately corrupt real rows to verify that audits detect errors.
    original = next(r for r in rows if r['protected_spans'])
    changed = {**original, 'id': original['id'] + '-bad', 'input': '!' + original['input']}
    leaked = {**original, 'id': original['id'] + '-leak',
              'split': 'test' if original['split'] != 'test' else 'train'}
    for corrupted in (changed, leaked):
        try:
            validate_rows(rows + [corrupted], forbidden)
        except ValueError:
            pass
        else:
            raise AssertionError('Dataset corruption was not detected')
    return 'passed'


# Encode stable JSONL so split contents and hashes can be compared between runs.
def encode_jsonl(rows):
    return ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows)


# Load a published split only after its checksum and row count have been verified.
def read_split(directory, manifest, split):
    path = directory / f'{split}.jsonl'
    if sha256(path) != manifest['files'][split]['sha256']:
        raise ValueError(f'{split} checksum mismatch in {directory.name}')
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    if len(rows) != manifest['splits'][split]['rows'] or any(r['split'] != split for r in rows):
        raise ValueError(f'{split} content does not match the manifest')
    return rows


# Audit all normalized targets and check train inputs against both frozen comparison sets.
def audit_mixed_splits(datasets, cases, held_out):
    from itertools import combinations

    forbidden = {normalized(r[field]) for r in cases for field in ('input', 'target')}
    checks = validate_rows([r for rows in datasets.values() for r in rows], forbidden)
    targets = {key: {normalized(r['target']) for r in rows} for key, rows in datasets.items()}
    targets['diagnostic_200'] = {normalized(r['target']) for r in cases}
    targets['held_out_22'] = {normalized(r['target']) for r in held_out}
    intersections = {f'{a}/{b}': len(targets[a] & targets[b])
                     for a, b in combinations(targets, 2)
                     if (a, b) != ('diagnostic_200', 'held_out_22')}
    if any(intersections.values()):
        raise ValueError(f'Normalized target overlap: {intersections}')
    return {**checks, 'normalized_target_intersections': intersections,
            'diagnostic_held_out_shared': len(targets['diagnostic_200'] & targets['held_out_22'])}


# Refuse any changes to a published split or its frozen comparison artifact.
def write_immutable(path, payload):
    if path.exists():
        if path.read_text(encoding='utf-8') != payload:
            raise ValueError(f'Immutable dataset file changed: {path.name}')
        return
    path.write_text(payload, encoding='utf-8')


# Recheck the frozen comparison artifacts and split membership before inspecting or training.
def verify_mixed_dataset(root, directory, manifest):
    from armtype.evaluation.diagnostic import mixed_comparison

    datasets = {split: read_split(directory, manifest, split) for split in QUOTAS}
    cases, _, held_out, hashes = mixed_comparison(root)
    path = directory / 'held-out-22.jsonl'
    frozen = manifest['comparison']
    if (hashes != frozen['source_sha256'] or sha256(path) != frozen['held_out_sha256']
            or path.read_text(encoding='utf-8') != encode_jsonl(held_out)):
        raise ValueError('Frozen 22-case comparison changed')
    return datasets, audit_mixed_splits(datasets, cases, held_out)


# Build and validate the pilot splits on Modal before exposing them to training.
def run(root=Path('/workspace')):
    require_modal()
    # Run focused regression checks before using the generator on the corpus.
    spelling_checks = romanization_checks()
    assert list(clean_candidates(['Ես իրականցրել եմ իմ վաղեմի երազանքը։'])) == ['Ես իրականացրել եմ իմ վաղեմի երազանքը։']
    assert list(clean_candidates(['«Այս նախադասության չակերտը փակված չէ։'])) == []
    assert issue_group('data_evnmag/evnmag71/Hasmik/a.docx') == issue_group('data_evnmag/evnmag71/Nare/b.docx')
    # Preserve the old rows and freeze the comparison before generating any new inputs.
    from armtype.evaluation.diagnostic import mixed_comparison

    previous = root / 'data/splits/pilot-v3'
    original = json.loads((previous / 'manifest.json').read_text(encoding='utf-8'))
    legacy = {split: read_split(previous, original, split) for split in QUOTAS}
    diagnostic, _, held_out, comparison_hashes = mixed_comparison(root)
    forbidden = {normalized(c[field]) for c in diagnostic for field in ('input', 'target')}
    occupied = {normalized(row[field]) for split in legacy.values()
                for row in split for field in ('input', 'target')}
    anchors = list(mixed_v4_anchors())
    new_rows, generation_audit = make_rows(anchors, forbidden | occupied)
    new_counts = {split: len({r['anchor_id'] for r in new_rows if r['split'] == split})
                  for split in QUOTAS}
    if new_counts != {'train': 1200, 'validation': 120, 'test': 120}:
        raise ValueError(f'Expected 1,440 distinct new sentences: {new_counts}')

    # Check every split pair and both comparison sets before writing dataset files.
    datasets = {split: legacy[split] + [r for r in new_rows if r['split'] == split] for split in QUOTAS}
    checks = audit_mixed_splits(datasets, diagnostic, held_out)
    negative_checks([row for rows in datasets.values() for row in rows], forbidden)
    # Resolve the versioned split directory so published files can be located consistently.
    directory = root / 'data/splits' / VERSION
    directory.mkdir(parents=True, exist_ok=True)
    # Persist the same 22 case positions with their original inputs, targets and baseline outputs.
    held_path = directory / 'held-out-22.jsonl'
    write_immutable(held_path, encode_jsonl(held_out))
    files, split_stats = {}, {}
    for split in QUOTAS:
        # Materialize one split at a time and record its checksum for later validation.
        selected = datasets[split].copy()
        # Shuffle only after grouping/splitting and generation, with a fixed seed.
        import random
        random.Random(SEED).shuffle(selected)
        payload = encode_jsonl(selected)
        path = directory / f'{split}.jsonl'
        write_immutable(path, payload)
        files[split] = {'path': str(path), 'sha256': sha256(path)}
        split_stats[split] = {'rows': len(selected),
            'anchors': len({r['anchor_id'] for r in selected}),
            'added_rows': len(selected) - len(legacy[split]),
            'added_anchors': new_counts[split],
            'added_suffix_rows': sum(bool(r.get('has_armenian_suffix')) for r in selected),
            'source_groups': len({r['group_id'] for r in selected}),
            'categories': dict(Counter(r['category'] for r in selected)),
            'rows_with_protected_Latin': sum(bool(r['protected_spans']) for r in selected),
            'max_input_bytes': max(len(r['input'].encode('utf-8')) for r in selected),
            'max_target_bytes': max(len(r['target'].encode('utf-8')) for r in selected)}
    # Keep the selected source anchors and review sample for auditing the generated pairs.
    processed = root / 'data/processed' / VERSION
    processed.mkdir(parents=True, exist_ok=True)
    (processed / 'anchors.jsonl').write_text(encode_jsonl(anchors), encoding='utf-8')
    sample = []
    for split in QUOTAS:
        for category in ('corpus', 'synthetic-mixed', 'synthetic-english'):
            sample.extend([r for r in datasets[split] if r['category'] == category][:3])
        sample.extend([r for r in new_rows if r['split'] == split and r['variant'] == 0][:3])
    (processed / 'review-sample.jsonl').write_text(encode_jsonl(sample), encoding='utf-8')
    # Record the source license and transformations so published inputs remain attributable.
    attribution = '''# Attribution and modifications

Source: Yerevan City Magazine, Qaghaki Amsagir LLC
https://www.openslr.org/153/ ; https://evnmag.com/
License: CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/
Derived text dataset released with the same CC BY-SA 4.0 terms.
Modifications: DOCX main-body XML text extraction, Unicode NFC, whitespace and
soft-hyphen cleanup, heuristic sentence segmentation, length/language filtering,
the targeted typo correction իրականցրել -> իրականացրել and exclusion of sentences
with unequal counts of Armenian opening/closing guillemets,
deduplication, magazine-issue split, synthetic romanization and authored auxiliary
mixed/English templates. Original source identifiers are retained in every row.
Auxiliary templates authored for ArmType and provided under CC BY-SA 4.0.
No endorsement by the original publisher is implied.
16 legacy .doc files exist in the archive; this pipeline uses only .docx files.
'''
    write_immutable(directory / 'ATTRIBUTION.md', attribution +
                    '\nPilot-v4 preserves pilot-v3 rows and adds authored mixed-language templates and suffix variants.\n')
    # Publish the split statistics and checksums so later jobs can verify the dataset they read.
    result = {'version': VERSION, 'extends': 'pilot-v3',
              'created_at_utc': datetime.now(timezone.utc).isoformat(),
              'seed': SEED, 'source': original['source'], 'files': files, 'splits': split_stats,
              'new_mixed_anchors': new_counts, 'new_term_rows': dict(Counter(r['term_kind'] for r in new_rows)),
              'comparison': {'held_out_count': len(held_out), 'held_out_sha256': sha256(held_path),
                             'source_sha256': comparison_hashes},
              'checks': checks, 'romanization_checks': spelling_checks, 'negative_audit_checks': 'passed',
              'spelling_policy': 'Compact preferred spellings plus weighted word-level alternatives; weights are provisional, not measured human frequencies',
              'target_cleaning': 'իրականցրել -> իրականացրել; exclude sentences with unbalanced Armenian guillemets',
              'legacy_split_files': original['files'],
              'generation_audit': generation_audit,
              'code_sha256': {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')},
              'review_sample': str(processed / 'review-sample.jsonl'),
              'attribution': str(directory / 'ATTRIBUTION.md'),
              'limitations': [
                  'Synthetic romanized inputs; not a natural human-written benchmark',
                  'Corpus, sentence segmentation and auxiliary templates await human review',
                  'Only exact normalized duplicates excluded; paraphrase and near-duplicate leakage not audited',
                  'Synthetic test is for pipeline evaluation, not the independent final test',
                  '16 legacy .doc files were not converted',
                  'Documents without a reliable magazine issue ID were excluded',
              ], 'gpu_used': False, 'model_training_started': False}
    (directory / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


# Verify saved split checksums and counts before showing a small review sample.
def inspect_prepared(root=Path('/workspace')):
    """Check committed files and return a small review sample, not the full data."""
    require_modal()
    directory = root / 'data/splits' / VERSION
    info = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    # Return a compact independent audit of the committed files to the launcher.
    datasets, checks = verify_mixed_dataset(root, directory, info)
    return {'persisted_files': 'checksums-and-counts-verified', 'rows': sum(map(len, datasets.values())),
            'checks': checks, 'splits': info['splits'], 'comparison': info['comparison']}


# Publish a versioned extension without changing the existing pilot or comparison datasets.
def prepare_chat_pairs(payload_base64, root=Path('/workspace')):
    require_modal()
    from base64 import b64decode
    from difflib import SequenceMatcher
    from tempfile import TemporaryDirectory

    from armtype.evaluation.diagnostic import mixed_comparison

    # Verify the published split hashes and keep both frozen comparison sets in the audit.
    pilot = root / 'data/splits' / VERSION
    published = json.loads((pilot / 'manifest.json').read_text(encoding='utf-8'))
    pilot_rows, _ = verify_mixed_dataset(root, pilot, published)
    cases, _, held_out, comparison_hashes = mixed_comparison(root)
    references = {f'{VERSION}/{split}': rows for split, rows in pilot_rows.items()}
    references.update({'diagnostic_200': cases, 'held_out_22': held_out})
    reference_keys = {
        name: {field: {normalized(r[field]) for r in rows} for field in ('input', 'target')}
        for name, rows in references.items()
    }

    # Assign each anonymous chat to one split and reject private or conflicting input rows.
    natural = json.loads(b64decode(payload_base64, validate=True))
    if not isinstance(natural, list) or not 30 <= len(natural) <= 50:
        raise ValueError('Expected 30 to 50 reviewed natural chat examples')
    splits = {'train': [], 'test': []}
    group_splits, seen_inputs, seen_targets = {}, set(), set()
    excluded = Counter()
    for index, row in enumerate(natural, 1):
        # Preserve the message and reference verbatim while using normalized keys for checks.
        group, split = row['group'], row['split']
        source, target = row['input'], row['target']
        if split not in splits or not re.fullmatch(r'chat-[0-9]{2}', group):
            raise ValueError(f'Invalid group or split on row {index}')
        if group_splits.setdefault(group, split) != split:
            raise ValueError(f'Chat group assigned to two splits: {group}')
        if (not 6 <= len(source) <= 300 or not 6 <= len(target) <= 350
                or re.search(r'https?://|[@\r\n<>]|(?:\d{1,3}\.){3}\d{1,3}|'
                             r'\b(?:token|password|credential|ssh)\b', source + ' ' + target, re.I)
                or not re.search(r'[A-Za-z]', source) or not re.search(r'[\u0531-\u0587]', target)):
            raise ValueError(f'Invalid or sensitive text on row {index}')
        input_key, target_key = normalized(source), normalized(target)
        if not input_key or not target_key or input_key in seen_inputs or target_key in seen_targets:
            raise ValueError(f'Duplicate or empty normalized pair on row {index}')
        seen_inputs.add(input_key)
        seen_targets.add(target_key)

        # Exclude pre-existing exact overlaps before publishing any new pair.
        overlaps = [name for name, keys in reference_keys.items()
                    if input_key in keys['input'] or target_key in keys['target']]
        if overlaps:
            excluded.update(overlaps)
            continue
        family = f'chat-pair-{index:03d}'
        splits[split].append({
            'id': family, 'anchor_id': family, 'group': group, 'split': split,
            'input': source, 'target': target, 'source': 'natural-chat',
        })

    # Check likely near duplicates between the natural train and test before augmenting.
    near_duplicates = []
    for train in splits['train']:
        for test in splits['test']:
            for field in ('input', 'target'):
                left, right = normalized(train[field]), normalized(test[field])
                if min(len(left), len(right)) >= 12 and SequenceMatcher(None, left, right).ratio() >= 0.88:
                    near_duplicates.append((train['id'], test['id'], field))
    if near_duplicates:
        raise ValueError(f'Cross-split near duplicates require review: {near_duplicates}')
    if sum(map(len, splits.values())) < 30 or not splits['train'] or not splits['test']:
        raise ValueError(f'Too few disjoint examples after overlap checks: {dict(excluded)}')

    # Add at most one adjacent-letter typo to reviewed Armenian tokens in each train anchor.
    natural_counts = {split: len(rows) for split, rows in splits.items()}
    occupied_inputs = seen_inputs | set().union(*(keys['input'] for keys in reference_keys.values()))
    for row in tuple(splits['train']):
        # Use only attested Armenian romanizations so protected English terms stay intact.
        source = row['input']
        for match in re.finditer(r'\b(?:hima|vorovhetev|manramasn|hajordy|hamakargchi|'
                                 r'ashxatanqy|hamapatasxan|tvyalner|skzbic|hashvarky)\b', source):
            start = match.start()
            altered = source[:start] + source[start + 1] + source[start] + source[start + 2:]
            key = normalized(altered)
            if key in occupied_inputs:
                continue
            occupied_inputs.add(key)
            splits['train'].append({**row, 'id': row['id'] + '-typo', 'input': altered,
                                    'source': 'synthetic-typo'})
            break

    # Recheck both normalized fields across every new split and each frozen reference.
    keys = {name: {field: {normalized(r[field]) for r in rows} for field in ('input', 'target')}
            for name, rows in splits.items()}
    intersections = {
        f'chat/{left}:{right}': {field: len(fields[field] & other[field]) for field in fields}
        for left, fields in keys.items()
        for right, other in reference_keys.items()
    }
    intersections['chat/train:chat/test'] = {
        field: len(keys['train'][field] & keys['test'][field]) for field in ('input', 'target')
    }
    if any(count for counts in intersections.values() for count in counts.values()):
        raise ValueError('Cross-split normalized overlap after augmentation')

    # Stage the complete version, then publish it together. Reruns must match byte for byte.
    directory = root / 'data/splits/chat-natural-v1'
    files = {f'{name}.jsonl': encode_jsonl(rows) for name, rows in splits.items()}
    report = {
        'dataset': str(directory), 'input_rows': len(natural), 'natural_rows': natural_counts,
        'rows': {name: len(rows) for name, rows in splits.items()},
        'groups': {name: len({r['group'] for r in rows}) for name, rows in splits.items()},
        'excluded_reference_overlaps': dict(excluded), 'normalized_intersections': intersections,
        'cross_chat_split_near_duplicates': len(near_duplicates),
        'frozen_comparisons': comparison_hashes | {'held_out_22': published['comparison']['held_out_sha256']},
        'files': {name: digest(contents) for name, contents in files.items()},
    }
    files['manifest.json'] = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + '\n'
    with TemporaryDirectory(prefix='.chat-natural-', dir=directory.parent) as temporary:
        # Publish via a same-directory rename and verify the winner if another run published first.
        staged = Path(temporary) / 'dataset'
        staged.mkdir()
        for name, contents in files.items():
            (staged / name).write_text(contents, encoding='utf-8')
        try:
            staged.rename(directory)
        except OSError:
            if not directory.is_dir():
                raise
            if any(not (directory / name).is_file() or sha256(directory / name) != digest(contents)
                   for name, contents in files.items()):
                raise ValueError('Immutable chat-natural-v1 differs from the submitted dataset')
    return report

# Generate supervised contrast pairs with different sentence families in each split.
def contextual_rows():
    rows = {split: [] for split in ("train", "validation", "test")}

    # Attach role labels for exact English spans and the ambiguous Armenian word.
    def add(split, family, source, target, category, focus):
        group = rows[split]
        group.append({"id": f"context-{split}-{len(group):03d}", "group_id": family, "input": source,
                      "target": target, "category": category, "focus": focus})

    # Vary objects, verbs, people and spelling jointly in training.
    objects = [("grichy", "գրիչը"), ("namaky", "նամակը"), ("tikety", "տոմսը"),
               ("fayly", "ֆայլը"), ("banalin", "բանալին"), ("patkery", "պատկերը"),
               ("texy", "տեղը"), ("tsanucumy", "ծանուցումը"), ("hosanqy", "հոսանքը"),
               ("pastatughty", "փաստաթուղթը")]
    for roman, armenian in objects:
        for command, rendered in [("ber indz", "բեր ինձ"), ("togh stex", "թող ստեղ"),
                                  ("noric cuyc tur", "նորից ցույց տուր"), ("tareq verev", "տարեք վերև"),
                                  ("vercreq sexanic", "վերցրեք սեղանից"), ("pahir qez mot", "պահիր քեզ մոտ")]:
            add("train", "object-command", f"es {roman} {command}", f"Էս {armenian} {rendered}", "demonstrative", "Էս")
        for verb, rendered in [("uzum em vercnel", "ուզում եմ վերցնել"), ("es arden stugel em", "ես արդեն ստուգել եմ"),
                               ("em yntrum", "եմ ընտրում")]:
            if verb.startswith("es "):
                add("train", "subject-after-object", f"{roman} {verb}", f"{armenian.capitalize()} {rendered}", "pronoun", "ես")
            else:
                add("train", "subject-before-object", f"es {roman} {verb}", f"Ես {armenian} {rendered}", "pronoun", "Ես")
    for roman, armenian in [("tarin", "տարին"), ("amisy", "ամիսը"), ("shabaty", "շաբաթը"),
                             ("amary", "ամառը"), ("aravoty", "առավոտը"), ("gishery", "գիշերը")]:
        for tail, rendered in [("im hamar dzvar er", "իմ համար դժվար էր"), ("shat arag ancav", "շատ արագ անցավ"),
                               ("shat hetaqrqir exav", "շատ հետաքրքիր եղավ"), ("amen inch poxvec", "ամեն ինչ փոխվեց")]:
            add("train", "period-description", f"es {roman} {tail}", f"Էս {armenian} {rendered}", "demonstrative", "Էս")

    # Teach verbatim English copying both by itself and inside differently ordered Armenian clauses.
    for term in ("my notebook", "my new account", "your draft", "the user guide", "our report",
                 "the latest build", "my inbox", "your booking", "the sample file", "my calendar",
                 "your message", "the design notes", "our plan", "my backup", "the demo link"):
        for sentence in (f"Keep {term} open for now.", f"Can you find {term} on the desk?",
                         f"Did you put {term} there or leave it at home?", f"I forgot {term} again."):
            add("train", "english-statement", sentence, sentence, "english-line", sentence)
        add("train", "mixed-tail", f"erb hasnes baci {term}", f"Երբ հասնես, բացի {term}", "english-span", term)
        add("train", "mixed-middle", f"khndrum em {term} u verjin orinaky nayir",
            f"Խնդրում եմ՝ {term} ու վերջին օրինակը նայիր", "english-span", term)
        add("train", "mixed-head", f"{term} petq e aysor noric stugel",
            f"{term} պետք է այսօր նորից ստուգել", "english-span", term)

    # Hold out sentence constructions and English phrases absent from the training templates.
    benchmarks = {
        "validation": [
            ("period-contrast", "es dzmery ancacic aveli tsurt er", "Էս ձմեռը անցածից ավելի ցուրտ էր", "demonstrative", "Էս"),
            ("period-contrast", "es erku amis artasahmanum ei", "Ես երկու ամիս արտասահմանում էի", "pronoun", "Ես"),
            ("conditional-command", "ete hnaravor e es poqry indz tvetsreq", "Եթե հնարավոր է, էս փոքրը ինձ տվեք", "demonstrative", "էս"),
            ("conditional-command", "ete uzes es el kognem", "Եթե ուզես, ես էլ կօգնեմ", "pronoun", "ես"),
            ("interrogative-identity", "Would my sister recognize this street?", "Would my sister recognize this street?", "english-line", "Would my sister recognize this street?"),
            ("interrogative-identity", "Are those my keys or yours?", "Are those my keys or yours?", "english-line", "Are those my keys or yours?"),
            ("embedded-explanation", "qani vor my passport korav es chem karox gal", "Քանի որ my passport կորավ, ես չեմ կարող գալ", "english-span", "my passport"),
            ("embedded-explanation", "aysor chem tesel the registration email", "Այսօր չեմ տեսել the registration email", "english-span", "the registration email"),
        ],
        "test": [
            ("noun-in-question", "es ergy ov e ergel", "Էս երգը ո՞վ է երգել", "demonstrative", "Էս"),
            ("noun-in-question", "es ov em vor aydpes voroshem", "Ես ո՞վ եմ, որ այդպես որոշեմ", "pronoun", "Ես"),
            ("noun-in-question", "es dasn inchqan er tevel", "Էս դասն ինչքա՞ն էր տևել", "demonstrative", "Էս"),
            ("answer-focus", "henc es ei qo zangin spasoxy", "Հենց ես էի քո զանգին սպասողը", "pronoun", "ես"),
            ("answer-focus", "ete du chgitas es el chgitem", "Եթե դու չգիտես, ես էլ չգիտեմ", "pronoun", "ես"),
            ("soft-request", "es shrjany kareli e kapuyt nerkel", "Էս շրջանը կարելի է կապույտ ներկել", "demonstrative", "Էս"),
            ("soft-request", "es shory karox es motetsnel", "Էս շորը կարո՞ղ ես մոտեցնել", "demonstrative", "Էս"),
            ("soft-request", "es paymany karox eq poxel minchev ereko", "Էս պայմանը կարո՞ղ եք փոխել մինչև երեկո", "demonstrative", "Էս"),
            ("personal-observation", "es aveli shut ei spasum patasxanin", "Ես ավելի շուտ էի սպասում պատասխանին", "pronoun", "Ես"),
            ("personal-observation", "es te du piti patasxanenq es harcin", "Ես թե՞ դու պիտի պատասխանենք էս հարցին", "pronoun", "Ես"),
            ("english-time-adjunct", "Before I leave, where should I put my badge?", "Before I leave, where should I put my badge?", "english-line", "Before I leave, where should I put my badge?"),
            ("english-time-adjunct", "After lunch my phone stopped working.", "After lunch my phone stopped working.", "english-line", "After lunch my phone stopped working."),
            ("english-coordination", "Can my guests sit here, or is this table reserved?", "Can my guests sit here, or is this table reserved?", "english-line", "Can my guests sit here, or is this table reserved?"),
            ("english-coordination", "Either call my brother or wait outside.", "Either call my brother or wait outside.", "english-line", "Either call my brother or wait outside."),
            ("mixed-question", "es qez my travel dates uxarkel em te che", "Ես քեզ my travel dates ուղարկել եմ, թե՞ չէ", "english-span", "my travel dates"),
            ("mixed-question", "ov giti vortex e the shared folder", "Ո՞վ գիտի՝ որտեղ է the shared folder", "english-span", "the shared folder"),
            ("mixed-reason", "my flight details petq ekan vor anuny chsxalem", "my flight details պետք եկան, որ անունը չսխալեմ", "english-span", "my flight details"),
            ("mixed-reason", "chem karox bacel your spreadsheet qani vor mutq chunem", "Չեմ կարող բացել your spreadsheet, քանի որ մուտք չունեմ", "english-span", "your spreadsheet"),
        ],
    }
    for split, entries in benchmarks.items():
        for case in entries:
            add(split, *case)
    return rows


# Keep the contextual experiment reproducible and independent of frozen reference material.
def attach_contextual(data, manifest, pilot):
    from collections import Counter
    from armtype.evaluation.diagnostic import mixed_comparison

    # Exclude previously seen text from the new benchmark and frozen evaluation from training.
    root = Path("/workspace")
    old = []
    for split in ("train", "validation"):
        path = root / "data/splits/context-expanded-v1" / f"{split}.jsonl"
        old.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    diagnostic, _, held_out, _ = mixed_comparison(root)
    frozen = [*diagnostic, *held_out, *pilot["validation"], *pilot["test"],
              *(row for split in data["evaluation"].values() for row in split)]
    fields = ("input", "target")
    blocked = {field: {normalized(row[field]) for row in frozen} for field in fields}
    seen = {field: blocked[field] | {normalized(row[field]) for row in old + pilot["train"] + data["train"]}
            for field in fields}
    groups = contextual_rows()

    # Reserve the fresh test and validation text before accepting synthetic training examples.
    for split in ("test", "validation", "train"):
        exclusion = blocked if split == "train" else seen
        selected = []
        for row in groups[split]:
            keys = {field: normalized(row[field]) for field in fields}
            if all(keys[field] and keys[field] not in exclusion[field] for field in fields):
                selected.append(row)
                for field, value in keys.items():
                    exclusion[field].add(value)
                    if split != "train":
                        blocked[field].add(value)
        groups[split] = selected
    for split, rows in groups.items():
        if len({row["category"] for row in rows}) != 4:
            raise ValueError(f"Missing a contextual category in {split}")
        families = {row["group_id"] for row in rows}
        if any(families & {row["group_id"] for row in other} for name, other in groups.items() if name != split):
            raise ValueError("Contextual sentence family overlap")

    # Keep a compact development probe for speed while retaining the entire legacy test suite.
    data["train"] = data["train"] + groups["train"]
    guard = sorted(pilot["validation"], key=lambda row: row["id"])[::7][:72]
    data["validation"] = groups["validation"] + guard
    data["contextual_validation"] = groups["validation"]
    data["evaluation"]["contextual-test"] = groups["test"]
    manifest["contextual_counts"] = {split: dict(Counter(row["category"] for row in rows)) for split, rows in groups.items()}
    manifest["files"]["contextual-generated"] = {
        "sha256": hashlib.sha256(json.dumps(groups, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    }
    return data, manifest

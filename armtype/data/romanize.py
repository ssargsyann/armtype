"""Compact preferred spellings and controlled word-level alternatives.

Weights are provisional engineering choices, not measured usage frequencies.
"""
import random
import re

# Pin the compact mapping and variant weights so dataset generation is repeatable.
VERSION = 'word-profiles-v1'
BASE = dict(zip('աբգդեզէըթժիլխծկհձղճմյնշոչպջռսվտրցւփքևօֆ',
    ('a','b','g','d','e','z','e','y','t','zh','i','l','x','ts','k','h',
     'dz','gh','ch','m','y','n','sh','o','ch','p','j','r','s','v','t',
     'r','c','v','p','q','ev','o','f'), strict=True))
PROFILES = ('compact', 'digraph', 'onset', 'vowels', 'aspirated')
WEIGHTS = (70, 20, 5, 3, 2)
# Recognize existing Latin spans so names, addresses and identifiers can be copied.
LATIN = r'[A-Za-z][A-Za-z0-9_./:@+\-]*'
SEGMENTS = re.compile(r'[Ա-Ֆա-ֆև]+|' + LATIN + r'|.', re.DOTALL)


# Apply a word profile to produce controlled spelling variants of the same Armenian word.
def _word(word, profile, rng, varied):
    word = word.lower()
    output, i = [], 0
    overrides = {'digraph': {'խ': 'kh', 'ք': 'k', 'ց': 'ts', 'ծ': 'c'},
                 'aspirated': {'թ': 'th', 'փ': 'ph'}}.get(profile, {})
    # Read the Armenian vowel pair together before applying single-letter spellings.
    while i < len(word):
        if word[i:i+2] == 'ու':
            output.append('ou' if profile == 'vowels' else 'u')
            i += 2
            continue
        char = word[i]
        value = overrides.get(char, BASE[char])
        if i == 0 and profile == 'onset' and char in ('ե', 'ո'):
            value = 'ye' if char == 'ե' else 'vo'
        if char == 'ը' and varied and rng.random() < .15:
            value = ''
        output.append(value)
        i += 1
    return ''.join(output)


# Generate a Latin input and record copied spans so English and identifiers can be checked.
def romanize(target, seed, variant, *, join_suffix=False):
    if variant not in (0, 1):
        raise ValueError('Unknown romanization variant')
    rng = random.Random(seed)
    pieces, spans, length = [], [], 0
    # Convert Armenian runs and keep source and output offsets for copied Latin runs.
    for match in SEGMENTS.finditer(target):
        segment = match.group()
        if re.fullmatch(r'[Ա-Ֆա-ֆև]+', segment):
            profile = 'compact' if variant == 0 else rng.choices(PROFILES, WEIGHTS)[0]
            value = _word(segment, profile, rng, variant == 1)
        else:
            value = segment
            if re.fullmatch(LATIN, segment):
                # Keep the root exact and optionally join the romanized Armenian suffix in the input.
                has_suffix = segment.endswith('-') and re.fullmatch(r'[Ա-Ֆա-ֆև]', target[match.end():match.end() + 1])
                root = segment[:-1] if has_suffix else segment
                if has_suffix and join_suffix:
                    value = root
                spans.append({'input_start': length, 'input_end': length + len(root),
                              'target_start': match.start(), 'target_end': match.start() + len(root),
                              'text': root})
        pieces.append(value)
        length += len(value)
    return ''.join(pieces), spans


# Probe preferred spellings, variant diversity and copied spans before materializing data.
def checks():
    assert romanize('նյութերում դասընթացի եմ', 0, 0)[0] == 'nyuterum dasyntaci em'
    assert romanize('օր որ', 0, 0)[0] == 'or or'
    # Verify both suffix spellings and the offsets of an identifier with digits.
    for joined, expected in ((False, 'bacir user_dev2-y'), (True, 'bacir user_dev2y')):
        text, spans = romanize('Բացիր user_dev2-ը', 0, 0, join_suffix=joined)
        assert text == expected and spans[0]['text'] == 'user_dev2'
        assert text[spans[0]['input_start']:spans[0]['input_end']] == 'user_dev2'
    source = 'Նյութերում GitHub և Python եմ նշում https://example.com me@example.org'
    for seed in range(100):
        for variant in (0, 1):
            text, spans = romanize(source, seed, variant)
            assert (text, spans) == romanize(source, seed, variant)
            assert [s['text'] for s in spans] == ['GitHub', 'Python', 'https://example.com', 'me@example.org']
            assert all(text[s['input_start']:s['input_end']] == source[s['target_start']:s['target_end']] == s['text'] for s in spans)
            assert not re.search(r'[Ա-Ֆա-ֆև]', text)
    # Measure spelling diversity over fixed seeds so the preferred forms remain dominant.
    outputs = [romanize('նյութերում դասընթացի եմ', seed, 1)[0].split() for seed in range(1000)]
    assert len({r[0] for r in outputs}) >= 3
    assert len({r[1] for r in outputs}) >= 3
    assert sum(r[0] == 'nyuterum' for r in outputs) > 600
    assert sum(r[1] == 'dasyntaci' for r in outputs) > 500
    assert sum(r[2] == 'em' for r in outputs) > 900
    english = 'I am in May or online'
    assert romanize(english, 42, 1)[0] == english
    return {'status': 'passed', 'preferred': 'nyuterum dasyntaci em', 'probe_seeds': 1000,
            'preferred_counts': {word: sum(r[i] == word for r in outputs)
                                 for i, word in enumerate(('nyuterum', 'dasyntaci', 'em'))},
            'word_variant_counts': [len({r[i] for r in outputs}) for i in range(3)]}

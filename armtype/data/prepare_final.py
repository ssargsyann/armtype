"""Build and independently audit the final ArmType dataset on Modal CPU."""

from collections import Counter
from contextlib import ExitStack
import bz2
from itertools import chain, combinations, product
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from armtype.data.prepare import (
    clean_candidates, contextual_rows, digest, docx_paragraphs, issue_group, normalized,
    read_split, split_for, verify_mixed_dataset,
)
from armtype.data.romanize import checks, romanize
from armtype.data.sources import fetch, sha256
from armtype.evaluation.checks import release_cases
from armtype.evaluation.diagnostic import mixed_comparison
from armtype.paths import require_modal


# Pin the source snapshot, the independent word quota, and the evaluation sizes.
VERSION = "final-800k-v1"
SPLITS = ("train", "validation", "test")
FIELDS = ("input", "target")
TRAIN_WORDS = 800_000
EVAL_TARGETS = 800
FOCUSED_PAIRS = 30_000
ARM_WORD = re.compile(r"[Ա-Ֆա-ֆև]+(?:[-’'][Ա-Ֆա-ֆև]+)*")
LATIN_WORD = re.compile(r"[A-Za-z]+")
PRIVATE = re.compile(r"https?://|www\.|@|[<>{}]|(?:\+?\d[\d .()-]{8,}\d)|\b(?:password|api[_ ]key)\b", re.I)
WIKI = "https://huggingface.co/datasets/wikimedia/wikipedia"
WIKI_REV = "4413abec2d63d3bb844cbe422b86ebe559bb3e2a"
WIKI_SHA = "00c217ae33d6956c2f2e8cd372e8b46222b9840170ac40c529a06d3029eda771"
TATOEBA = "https://tatoeba.org/en/downloads"
OPENSLR = "https://www.openslr.org/153/"
SOURCE_LICENSE = {WIKI: "CC BY-SA 3.0 / GFDL (Wikimedia snapshot)",
                  TATOEBA: "CC BY 2.0 FR", OPENSLR: "CC BY-SA 4.0",
                  "armtype-authored": "ArmType synthetic"}


# Compare punctuation, case and spacing independently of how a suffix is written.
def key(value):
    return normalized(value).replace(" ", "")


# Load every available frozen split and the benchmark files before accepting any rows.
def reference_sets(root):
    splits = root / "data/splits"
    pilot = splits / "pilot-v4"
    manifest = json.loads((pilot / "manifest.json").read_text(encoding="utf-8"))
    pilot_rows, _ = verify_mixed_dataset(root, pilot, manifest)
    diagnostic, _, held_out, _ = mixed_comparison(root)
    assert (len(pilot_rows["test"]), len(diagnostic), len(held_out)) == (705, 200, 22)
    references = {
        "pilot-v4/validation": pilot_rows["validation"], "pilot-v4/test": pilot_rows["test"],
        "diagnostic_200": diagnostic, "held_out_22": held_out, "release_cases": release_cases(),
        "contextual/validation": contextual_rows()["validation"], "contextual/test": contextual_rows()["test"],
    }
    # Reserve other legacy validation, natural chat and explicit holdout files as well.
    paths = [*splits.glob("*/validation.jsonl"), *splits.glob("*/test.jsonl"),
             *root.glob("data/raw/*/*holdout*.jsonl"), *root.glob("data/raw/*/benchmark-excluded.jsonl")]
    for path in sorted(paths):
        if path.parent.name in ("pilot-v4", VERSION) or path.parent.name.startswith("."):
            continue
        name = str(path.relative_to(root))
        with path.open(encoding="utf-8") as stream:
            references[name] = [json.loads(line) for line in stream if line.strip()]
    assert all(str(Path("data/splits") / version / "test.jsonl") in references
               for version in ("chat-natural-v1", "chat-natural-v2")), "Missing natural chat test"
    # Build exact text keys and source groups, keeping the 22 diagnostic cases intact.
    fields, groups, counts = {}, set(), {}
    for name, rows in references.items():
        values = {field: set() for field in FIELDS}
        for row in rows:
            for field, aliases in (("input", ("input", "source", "text")),
                                   ("target", ("target", "expected", "reference"))):
                value = next((row[a] for a in aliases if isinstance(row.get(a), str)), "")
                if value:
                    values[field].add(key(value))
            groups.update(row[field] for field in ("group_id", "group") if isinstance(row.get(field), str))
        if not rows or not any(values.values()):
            raise ValueError(f"No usable frozen examples: {name}")
        fields[name] = values
        counts[name] = len(rows)
    # Eliminate previous training sentences from the new target count.
    seen_training = set()
    for path in sorted(splits.glob("*/train.jsonl")):
        if path.parent.name != VERSION and not path.parent.name.startswith("."):
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    seen_training.update(key(row[field]) for field in FIELDS if isinstance(row.get(field), str))
    return fields, groups, counts, seen_training


# Yield documented Armenian paragraphs from the cached magazine and the Tatoeba snapshot.
def existing_documents(root, metadata):
    archive, source = fetch(root)
    metadata[OPENSLR] = source
    with tarfile.open(archive, "r|gz") as corpus:
        for member in corpus:
            path = PurePosixPath(member.name)
            if (not member.isfile() or path.suffix != ".docx" or member.size > 25 * 1024 * 1024
                    or any(part.startswith("._") for part in path.parts)):
                continue
            if not any(re.fullmatch(r"evnmag\d+", part, re.I) for part in path.parts):
                continue
            # Skip corrupt source documents without repairing or rewriting the archive.
            try:
                paragraphs = docx_paragraphs(corpus.extractfile(member).read())
            except (BadZipFile, KeyError, ParseError, ValueError):
                continue
            yield OPENSLR, issue_group(member.name), member.name, paragraphs
    # Keep the published sentence IDs so the official export remains attributable.
    source_path = root / "data/raw/context-expanded-v1/tatoeba.source"
    with source_path.open("rb") as stream:
        compressed = stream.read(3) == b"BZh"
    metadata[TATOEBA] = {"cached_file": str(source_path), "archive_sha256": sha256(source_path),
                         "license": SOURCE_LICENSE[TATOEBA]}
    with (bz2.open if compressed else open)(source_path, "rt", encoding="utf-8") as stream:
        for line in stream:
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) >= 3 and fields[0].isdigit() and fields[1] == "hye":
                identity, _, sentence = fields[:3]
                yield TATOEBA, f"tatoeba:{identity}", f"https://tatoeba.org/en/sentences/show/{identity}", [sentence]


# Read only a pinned Wikimedia shard and verify it before extracting article text.
def wiki_documents(root, metadata):
    from pyarrow.parquet import ParquetFile

    url = f"{WIKI}/resolve/{WIKI_REV}/20231101.hy/train-00000-of-00003.parquet"
    folder = root / "data/raw" / VERSION
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "hywiki-20231101-part-0.parquet"
    if not path.is_file() or sha256(path) != WIKI_SHA:
        # Download only inside Modal and promote the temporary file after validating its content.
        with TemporaryDirectory(prefix=".wiki-", dir=folder) as temporary:
            staged = Path(temporary) / path.name
            with urlopen(Request(url, headers={"User-Agent": "ArmType-research/1.0"}), timeout=90) as source:
                with staged.open("wb") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
            if sha256(staged) != WIKI_SHA:
                raise ValueError("Wikimedia shard checksum mismatch")
            staged.replace(path)
    metadata[WIKI] = {"download_url": url, "archive_sha256": WIKI_SHA, "license": SOURCE_LICENSE[WIKI]}
    for batch in ParquetFile(path).iter_batches(batch_size=64, columns=["id", "url", "text"]):
        for article in batch.to_pylist():
            yield WIKI, f"hywiki:{article['id']}", article["url"], article["text"].splitlines()


# Compose targeted contrast examples without deriving the gold text from the editor.
def focus_targets():
    names = ("Ջուլիկ", "Զաբել", "Մանե", "Մհեր", "Սիրանուշ", "Անահիտ", "Հրանտ", "Սարգիս",
             "Լեռնիկ", "Նարեկ", "Լուսինե", "Շուշան", "Վարդան", "Արմեն", "Գևորգ", "Հակոբ")
    places = ("Տաշքենդ", "Վանաձոր", "Իջևան", "Դիլիջան", "Սևան", "Արտաշատ", "Ջերմուկ",
              "Գորիս", "Թիֆլիս", "Կապան", "Սիսիան", "Ծաղկաձոր", "Ստեփանավան", "Աբովյան")
    times = ("այսօր", "երեկ", "առավոտյան", "երեկոյան", "անցած շաբաթ", "աշխատանքից հետո")
    terms = ("GitHub", "Python", "VS Code", "Google Drive", "user_dev", "release_v2", "v2",
             "API", "Docker", "meeting", "deadline", "the shared folder", "my calendar",
             "pull request", "Zoom", "feedback", "Slack", "backup", "dashboard", "report")
    english_names = ("John Smith", "Emily Brown", "Anna Green", "Rachel Lee", "David Miller", "Julia White",
                     "Michael Wilson", "Sam Taylor", "Julik Brooks", "Robert Evans", "Alice Johnson")
    # Use grammatical definite forms and only add foreign suffixes where the phrase supports them.
    definite = {name: name + ("ն" if name.endswith("ե") else "ը") for name in names}
    for name, place, time in product(names, places, times):
        yield "names", f"Բարև, {name} ջան, դու {time} {place}ո՞ւմ էիր։"
        yield "names", f"Իմ ընկերը՝ {definite[name]}, ծնվել է {place}ում։"
        yield "places", f"{time.capitalize()} {place}ից զանգեցին ու ասացին, որ հերթափոխը վերջացել է։"
        yield "places", f"{place}ի մասին դասընթացի նյութերում {time} մի հետաքրքիր բան կարդացի։"
    for name, term, time in product(english_names, terms, times):
        yield "foreign-names", f"{time.capitalize()} հանդիպեցի {name}-ին ու հարցրի «{term}» գրառման մասին։"
        yield "foreign-names", f"{name}-ը {time} խնդրեց ինձ ստուգել «{term}» վերնագրով գրառումը։"
    for place, term, time in product(places, terms, times):
        yield "mixed", f"{time.capitalize()} {place}ում նայեցի «{term}» վերնագրով գրառումը։"
        yield "mixed", f"Եթե {time} {place}ից նորից զանգեն, խնդրում եմ ուղարկիր «{term}» գրառման հղումը։"
        yield "mixed", f"Կարող ես ուղարկել «{term}» գրառման հղումը, երբ {time} հասնես {place}։"
    for name, term, time in product(names, terms, times):
        yield "mixed", f"{definite[name]} {time} հետաքրքրվեց՝ արդեն ստացե՞լ ենք «{term}» վերնագրով նամակը։"
        yield "spelling", f"Մենք {time} ընտանիքով պատրաստվում էինք դուրս գալ, բայց {definite[name]} զանգեց «{term}» գրառման համար։"
        yield "ambiguity", f"{definite[name]} կարծում է, որ {time} լավ օր է «{term}» գրառումը քննարկելու համար։"
    for name, place, time in product(names, places, times):
        yield "mixed-suffix", f"{definite[name]} {time} {place}ից Slack-ում ուղարկեց Python-ով գրված օրինակը։"
        yield "mixed-suffix", f"{definite[name]} {time} {place}ում հասցրեց GitHub-ից ներբեռնել անհրաժեշտ ֆայլերը։"
    for name, term in product(english_names, terms):
        yield "english-copy", f"{name} asked me to check {term} before lunch."


# Generate variants with exact Latin spans and optionally transpose an Armenian-derived word.
def variants(target, seed, focused):
    yield romanize(target, seed, 0)
    yield romanize(target, seed + 1, 1, join_suffix=focused)
    yield romanize(target, seed + 2, 1)
    if focused:
        # Change just one internal letter pair outside the protected English spans.
        text, spans = romanize(target, seed + 3, 1)
        candidates = [m for m in LATIN_WORD.finditer(text) if len(m.group()) >= 5
                      and all(m.end() <= s["input_start"] or m.start() >= s["input_end"] for s in spans)]
        if candidates:
            start = candidates[seed % len(candidates)].start() + 1
            yield text[:start] + text[start + 1] + text[start] + text[start + 2:], spans


# Verify persisted splits independently against both frozen and newly held-out data.
def audit(root, directory, manifest):
    references, blocked_groups, counts, prior = reference_sets(root)
    data = {split: read_split(directory, manifest, split) for split in SPLITS}
    keys, groups, anchors, ids, counted = {}, {}, {}, set(), set()
    train_words = 0
    for split, rows in data.items():
        keys[split] = {field: set() for field in FIELDS}
        groups[split], anchors[split] = set(), set()
        # Recount words once per approved, sourced train target and verify each copied span.
        for row in rows:
            source, target = row["input"], row["target"]
            input_key, target_key = key(source), key(target)
            if (row["id"] in ids or not input_key or not target_key or input_key in keys[split]["input"]
                    or max(len(source.encode()), len(target.encode())) > 360 or ARM_WORD.search(source)
                    or input_key in prior or target_key in prior):
                raise ValueError(f"Invalid or repeated pair: {row['id']}")
            ids.add(row["id"])
            keys[split]["input"].add(input_key)
            keys[split]["target"].add(target_key)
            groups[split].add(row["group_id"])
            anchors[split].add(row["anchor_id"])
            for span in row["protected_spans"]:
                if (source[span["input_start"]:span["input_end"]] != span["text"]
                        or target[span["target_start"]:span["target_end"]] != span["text"]):
                    raise ValueError(f"Protected Latin text changed: {row['id']}")
            if split == "train" and row["category"] == "sourced" and target_key not in counted:
                counted.add(target_key)
                train_words += len(ARM_WORD.findall(target))
    # Compare both fields, including input-to-target on identity examples.
    all_keys = {name: set().union(*values.values()) for name, values in (keys | references).items()}
    overlap = {
        f"{split} vs {name}": {
            **{field: len(keys[split][field] & reference[field]) for field in FIELDS},
            "any_text": len(all_keys[split] & all_keys[name]),
        }
        for split in SPLITS for name, reference in references.items()
    }
    overlap.update({
        f"{left} vs {right}": {
            **{field: len(keys[left][field] & keys[right][field]) for field in FIELDS},
            "any_text": len(all_keys[left] & all_keys[right]),
            "groups": len(groups[left] & groups[right]), "anchors": len(anchors[left] & anchors[right]),
        }
        for left, right in combinations(SPLITS, 2)
    })
    for split in SPLITS:
        overlap[f"{split} vs frozen groups"] = {"groups": len(groups[split] & blocked_groups)}
    if (any(n for checks in overlap.values() for n in checks.values()) or train_words < TRAIN_WORDS
            or train_words != manifest["unique_sourced_train_words"]):
        raise ValueError("Final overlap or word-count audit failed")
    return {"status": "passed", "reference_rows": counts, "intersections": overlap,
            "unique_sourced_train_words": train_words, "verified_file_sha256": True}


# Write one immutable dataset only after the staged files pass the complete audit.
def run(root=Path("/workspace"), verify_only=False):
    require_modal()
    directory = root / "data/splits" / VERSION
    if directory.exists() or verify_only:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        return manifest | {"audit": audit(root, directory, manifest)}
    checks()
    references, blocked_groups, _, prior = reference_sets(root)
    seen = prior.union(*(values[field] for values in references.values() for field in FIELDS))
    stats = {split: Counter() for split in SPLITS}
    excluded, provenance = Counter(), {}
    source_count = Counter()
    train_words = 0

    # Stream JSONL into a temporary directory so interrupted jobs cannot expose partial splits.
    with TemporaryDirectory(prefix=f".{VERSION}-", dir=directory.parent) as temporary:
        staged = Path(temporary)
        with ExitStack() as stack:
            files = {split: stack.enter_context((staged / f"{split}.jsonl").open("w", encoding="utf-8"))
                     for split in SPLITS}

            # Register one sentence family, with no duplicate input or target across splits.
            def add(target, group, split, source, origin, category):
                target_key = key(target)
                if not target_key or target_key in seen or len(target.encode()) > 360:
                    excluded["known_target"] += 1
                    return 0, 0
                anchor = digest(f"{group}\n{target}")
                seed = int(anchor[:16], 16)
                rows, inputs = [], set()
                for text, spans in variants(target, seed, category != "sourced"):
                    input_key = key(text)
                    if (not input_key or input_key in seen or input_key in inputs
                            or len(text.encode()) > 360):
                        continue
                    rows.append((text, spans))
                    inputs.add(input_key)
                    if len(rows) >= (3 if category != "sourced" else 2):
                        break
                if not rows:
                    excluded["no_valid_input"] += 1
                    return 0, 0
                seen.update(inputs | {target_key})
                for index, (text, spans) in enumerate(rows):
                    row = {"id": f"{anchor[:24]}-{index}", "anchor_id": anchor, "group_id": group,
                           "split": split, "input": text, "target": target, "protected_spans": spans,
                           "source": source, "source_id": origin, "license": SOURCE_LICENSE[source],
                           "category": category, "version": VERSION}
                    files[split].write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                stats[split]["rows"] += len(rows)
                stats[split]["anchors"] += 1
                stats[split][category + "_pairs"] += len(rows)
                source_count[f"{split} | {source}"] += len(rows)
                return len(rows), len(ARM_WORD.findall(target))

            # Count only fresh Armenian word occurrences, once per sourced train target.
            documents = chain(existing_documents(root, provenance), wiki_documents(root, provenance))
            for source, group, origin, paragraphs in documents:
                if group in blocked_groups:
                    excluded["frozen_source_group"] += 1
                    continue
                split = split_for(group)
                if split == "train" and train_words >= TRAIN_WORDS:
                    continue
                if split != "train" and stats[split]["anchors"] >= EVAL_TARGETS:
                    continue
                for index, target in enumerate(clean_candidates(paragraphs)):
                    if index >= 32:
                        break
                    if len(target.encode()) > 360 or PRIVATE.search(target):
                        continue
                    _, words = add(target, group, split, source, f"{origin}#sentence-{index}", "sourced")
                    if split == "train":
                        train_words += words
                    if (split == "train" and train_words >= TRAIN_WORDS
                            or split != "train" and stats[split]["anchors"] >= EVAL_TARGETS):
                        break
                if train_words >= TRAIN_WORDS and all(stats[s]["anchors"] >= EVAL_TARGETS for s in SPLITS[1:]):
                    break
            if train_words < TRAIN_WORDS or any(stats[s]["anchors"] < EVAL_TARGETS for s in SPLITS[1:]):
                raise ValueError(f"Source quota not reached: {train_words} Armenian words; {stats}")

            # Add a bounded set of targeted pairs while retaining the same test exclusions.
            focused = 0
            for family, target in sorted(focus_targets(), key=lambda item: digest(item[1])):
                pairs, _ = add(target, f"authored:{family}", "train", "armtype-authored", family, family)
                focused += pairs
                if focused >= FOCUSED_PAIRS:
                    break
            if focused < FOCUSED_PAIRS:
                raise ValueError(f"Focused quota not reached: {focused}")
        # Re-read the staged splits and publish the audited files and manifest together.
        report = {"dataset": str(directory), "splits": stats, "source_pair_counts": dict(source_count),
                  "sources": provenance, "excluded": dict(excluded), "focused_train_pairs": focused,
                  "unique_sourced_train_words": train_words,
                  "files": {s: {"sha256": sha256(staged / f"{s}.jsonl")} for s in SPLITS}}
        report["audit"] = audit(root, staged, report)
        (staged / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.rename(directory)
    return report

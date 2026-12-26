"""Download and inspect the licensed text corpus inside Modal only."""

from datetime import datetime, timezone
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile
from urllib.request import urlopen, Request

from armtype.paths import require_modal

# Pin the source and mirror order so cached data can be traced to the publisher.
SOURCE = 'https://www.openslr.org/153/'
URLS = [
    'https://openslr.trmal.net/resources/153/data_evnmag.tgz',
    'https://openslr.elda.org/resources/153/data_evnmag.tgz',
]


# Hash the file in chunks so large archives can be verified without loading them into memory.
def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


# Resolve the licensed archive in the Modal Volume and verify it before reuse.
def fetch(root=Path('/workspace')):
    require_modal()
    directory = root / 'data/raw/openslr153'
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / 'data_evnmag.tgz'
    metadata_path = directory / 'source.json'
    # Verify any cached file before reusing it to catch incomplete or modified downloads.
    if archive.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        if sha256(archive) != metadata['archive_sha256']:
            raise ValueError('Cached source archive checksum mismatch')
        return archive, metadata
    # Try the mirrors in order so temporary availability problems can be recovered.
    errors = []
    for url in URLS:
        partial = directory / 'download.partial'
        try:
            size = 0
            # Stream a bounded download to a partial file so it is never treated as complete during transfer.
            with urlopen(Request(url, headers={'User-Agent': 'ArmType-research/0.1'}), timeout=60) as response:
                with partial.open('wb') as stream:
                    while chunk := response.read(1024 * 1024):
                        size += len(chunk)
                        if size > 600 * 1024 * 1024:
                            raise ValueError('Source exceeds expected archive size bound')
                        stream.write(chunk)
            # Read the gzip header before promoting a complete download.
            with tarfile.open(partial, 'r:gz') as corpus:
                next(iter(corpus))
            partial.replace(archive)
            # Record the download hash and attribution so derived data has reproducible provenance.
            metadata = {
                'source': SOURCE, 'download_url': url,
                'title': 'Yerevan City Magazine / OpenSLR SLR153',
                'creator': 'Qaghaki Amsagir LLC (Yerevan City Magazine)',
                'license': 'CC BY-SA 4.0',
                'license_url': 'https://creativecommons.org/licenses/by-sa/4.0/',
                'archive_sha256': sha256(archive), 'archive_bytes': size,
                'downloaded_at_utc': datetime.now(timezone.utc).isoformat(),
                'modifications': 'Derived filtering, segmentation and romanization recorded in dataset manifest',
            }
            metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
            return archive, metadata
        except Exception as exc:
            errors.append(f'{url}: {type(exc).__name__}: {exc}')
    raise RuntimeError('\n'.join(errors))


# Count archive formats and preview a few entries to guide extraction without unpacking the corpus.
def inspect():
    archive, metadata = fetch()
    samples = []
    extensions = Counter()
    with tarfile.open(archive, 'r|gz') as corpus:
        for member in corpus:
            if member.isfile() and not any(p.startswith('._') or p == '.DS_Store' for p in Path(member.name).parts):
                extensions[Path(member.name).suffix.lower()] += 1
                if len(samples) >= 8:
                    continue
                stream = corpus.extractfile(member)
                raw = stream.read(4096)
                samples.append({'path': member.name, 'bytes': member.size,
                                'preview': raw.decode('utf-8', errors='replace')[:1000]
                                if Path(member.name).suffix.lower() in ('.txt', '.json', '.jsonl', '.tsv') else '(binary format)'})
    return {'source': metadata, 'extensions': dict(extensions), 'samples': samples}

"""Build and load the evaluated Eastern Armenian dictionary in the Modal web image."""

import hashlib
import html
from pathlib import Path
import re
from urllib.request import urlopen

from symspellpy import SymSpell, Verbosity


# Pin both corpus artifacts so an upstream change cannot silently alter the spell checker.
SOURCE = (
    "https://raw.githubusercontent.com/timarkh/uniparser-grammar-eastern-armenian/"
    "01acfa70478b838a802beb8b7fd0944a453fc5c1/wordlists/"
)
FREQUENCIES_SHA256 = "2ea76b4d2c7fa1a8fbe6fe3b9b59074e2f8e986ba3eed443d667a2e675a58363"
ANALYZED_SHA256 = "12e2310237541ae121b1a1d939c8b905e2805e1505087556edd4db5bd7ad89c6"
INDEX_PATH = Path("/opt/armtype-dictionary/uniparser.pkl")


# Adapt SymSpell to the editor's existing dictionary interface.
class ArmenianDictionary:
    # Load the artifact built into the image once per web worker.
    def __init__(self):
        self.index = SymSpell(max_dictionary_edit_distance=1, prefix_length=7)
        if not self.index.load_pickle(INDEX_PATH, compressed=False):
            raise ValueError("The Armenian spelling index could not be loaded")

    # Check the inflected form directly before asking for suggestions.
    def lookup(self, word):
        return word.casefold() in self.index.words

    # Preserve input capitalization while presenting one-edit candidates ordered by frequency.
    def suggest(self, word):
        results = self.index.lookup(word.casefold(), Verbosity.CLOSEST, max_edit_distance=1)
        for result in results:
            if word.isupper():
                yield result.term.upper()
            elif word[0].isupper():
                yield result.term.capitalize()
            else:
                yield result.term


# Build the index once in Modal so web startup does not fetch or parse the corpus.
def build_index():
    # Load corpus counts and verify the source before extracting candidate forms.
    with urlopen(SOURCE + "eanc_wordlist.csv", timeout=60) as stream:
        data = stream.read()
    if hashlib.sha256(data).hexdigest() != FREQUENCIES_SHA256:
        raise ValueError("Unexpected Armenian frequency-list checksum")
    frequencies = {}
    entry = re.compile(r'^\s*"?([Ա-Ֆա-և]+)"?(?:\s*[,;]\s*|\s+)"?([0-9]+)"?(?=$|[\s,;])')
    for line in data.decode("utf-8-sig").splitlines():
        match = entry.match(line)
        if match:
            word, count = match.groups()
            word = word.casefold()
            frequencies[word] = frequencies.get(word, 0) + int(count)

    # Keep only known Armenian forms that received morphological analyses.
    analyzed = set()
    word_tag = re.compile(r'<w(?:\s[^>]*)?>(.*?)</w>')
    markup = re.compile(r'<[^>]+>')
    checksum = hashlib.sha256()
    with urlopen(SOURCE + "eanc_wordlist_analyzed.txt", timeout=60) as stream:
        for line in stream:
            checksum.update(line)
            for fragment in word_tag.findall(line.decode("utf-8-sig")):
                word = html.unescape(markup.sub("", fragment)).strip().casefold()
                if word in frequencies:
                    analyzed.add(word)
    if checksum.hexdigest() != ANALYZED_SHA256 or len(analyzed) != 466400:
        raise ValueError("Unexpected Armenian analyzed word list")

    # Serialize the verified one-edit index for faster loading on new workers.
    index = SymSpell(max_dictionary_edit_distance=1, prefix_length=7)
    for word in sorted(analyzed):
        index.create_dictionary_entry(word, frequencies[word])
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    index.save_pickle(INDEX_PATH, compressed=False)


# Run corpus preparation only as a Modal image build command.
if __name__ == "__main__":
    build_index()

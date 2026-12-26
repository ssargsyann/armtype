"""Locate editable words and propose high-precision contextual corrections."""

from difflib import SequenceMatcher
from itertools import islice
import re
import unicodedata


# Treat technical literals and attached Armenian endings as one editable unit.
WORD = re.compile(r"[\w]+(?:[-'’][\w]+)*", re.UNICODE)
LATIN = re.compile(r"[A-Za-z]")
ARMENIAN = re.compile(r"[\u0531-\u0556\u0561-\u0587]")
ARMENIAN_WORD = re.compile(r"[\u0531-\u0556\u0561-\u0587]+")
TECH = re.compile(r"(?:[A-Za-z]+[0-9]+|[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+|API|GitHub|Python|Docker|Modal)")
ENDING = {"i": "ի", "in": "ին", "ic": "ից", "ov": "ով", "um": "ում", "y": "ը", "n": "ն"}
NATURAL = {"fayly": "ֆայլը", "faily": "ֆայլը", "nyuterum": "նյութերում",
           "nyuteri": "նյութերի", "dasyntaci": "դասընթացի", "dasynntaci": "դասընթացի"}
ENGLISH_PHRASES = (("yes", "or", "no"), ("deep", "learning"), ("git", "pull"), ("git", "push"),
                   ("pull", "request"), ("machine", "learning"), ("visual", "studio"))
# Treat a greeting followed by a title-case addressee as a single literal span.
ENGLISH_GREETINGS = (("hello",), ("hi",), ("hey",), ("good", "morning"), ("good", "afternoon"), ("good", "evening"))
ADDRESSEE = re.compile(r"[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)*")
ARMENIAN_ADDRESS = {"axper", "barev", "dzez", "jan", "inchpes"}
SENTENCE = re.compile(r"(?:(?<![^\W\d_])թ\.(?=[ \t]+\w)|[^.!?։\n])+[.!?։]*")
# Store vetted variants by whole stem so ambiguous letters keep their normal meanings elsewhere.
SPELLINGS = {"ashtarak": "Աշտարակ", "qaxaq": "քաղաք", "qaghaq": "քաղաք", "qaghak": "քաղաք",
             "kaghak": "քաղաք", "qaxak": "քաղաք", "kaxak": "քաղաք", "xosel": "խոսել",
             "gexecik": "գեղեցիկ", "gexecic": "գեղեցիկ", "geghecik": "գեղեցիկ", "geghetsik": "գեղեցիկ",
             "vedro": "վեդրո", "verdro": "վեդրո", "aystex": "այստեղ", "aystegh": "այստեղ",
             "anun": "անուն", "yntaniq": "ընտանիք", "yntanik": "ընտանիք",
             "entaniq": "ընտանիք", "entanikh": "ընտանիք",
             "titer": "թիթեռ", "titerr": "թիթեռ", "thither": "թիթեռ",
             "titerner": "թիթեռներ", "titerrner": "թիթեռներ", "thitherner": "թիթեռներ"}
SUFFIXES = sorted(ENDING, key=len, reverse=True)
# Use nearby Armenian modifiers and movement words to distinguish the common noun from the city.
ASHTARAK_NOUN = {"bardzr", "hin", "qar", "qaric", "poqr", "mets", "nor", "hasarak"}
ASHTARAK_PLACE = {"gnum", "gnal", "gnanq", "gnank", "gnaci", "gnacinq", "gnalu", "gal",
                  "gas", "ekel", "aprum", "ashxatum", "meknum", "veradarnum", "hasel"}
BRANDING = {"brending": "բրենդինգ"}
FOOD = {"fud": "ֆուդ"}
LAPTOP = {"laptop": "լապտոպ"}
# Recognize short direct commands without treating subordinate clauses as direct commands.
DIRECT_COMMANDS = {"vercreq", "vercrek", "vertsreq", "vercru", "bereq", "berek", "ber",
                   "baceq", "bacir", "nayeq", "nayir", "dreq", "dir", "kardaceq", "karda",
                   "tar", "tareq", "tarek"}
CLAUSE_MARKERS = {"em", "ei", "uzum", "gitem", "mtacum", "asum", "asem", "asaci", "vor", "or", "ete", "erb"}
# A period followed by a third-person predicate can refer to “this year/month/week”.
TIME_PERIODS = {"tari", "tarin", "tarva", "amis", "amisy", "amsva", "shabat", "shabaty", "shabatva"}
TIME_PREDICATES = {"e", "er", "ancav", "exav", "klini"}
RELATIVE_TIME = {"anc", "heto", "araj", "arach"}


# Keep exact spelling distinctions in both replaced words and saved context.
def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split()).rstrip(".!?։")


# Share JavaScript's offset units so edits still target correctly after emoji.
def utf16_length(text):
    return len(text.encode("utf-16-le")) // 2


# Look up a whole stem first, then try only known grammatical suffixes.
def stem_form(original, stems):
    key = original.casefold()
    if key in stems:
        return stems[key], ""
    for suffix in SUFFIXES:
        if key.endswith(suffix):
            stem = key[:-len(suffix)].removesuffix("-")
            if stem in stems:
                return stems[stem], ENDING[suffix]
    return None, ""


# Return a suggestion only for an unknown Armenian word with a nearby dictionary form.
def orthography(word, dictionary):
    if not dictionary or not ARMENIAN_WORD.fullmatch(word) or not 3 <= len(word) <= 18 or dictionary.lookup(word):
        return None, False
    nearby = []
    for suggestion in islice(dictionary.suggest(word), 8):
        if ARMENIAN_WORD.fullmatch(suggestion) and one_edit(word.casefold(), suggestion.casefold()):
            nearby.append(suggestion)
    return (nearby[0], len(nearby) == 1) if nearby else (None, False)


# Bound fuzzy spelling to a single insertion, removal, substitution or swap.
def one_edit(left, right):
    if left == right or abs(len(left) - len(right)) > 1:
        return False
    if len(left) == len(right):
        differences = [i for i, pair in enumerate(zip(left, right)) if pair[0] != pair[1]]
        return len(differences) == 1 or (len(differences) == 2 and differences[1] == differences[0] + 1
                                       and left[differences[0]:differences[1] + 1] == right[differences[0]:differences[1] + 1][::-1])
    shorter, longer = sorted((left, right), key=len)
    mismatch = next((i for i, pair in enumerate(zip(shorter, longer)) if pair[0] != pair[1]), len(shorter))
    return shorter == longer[:mismatch] + longer[mismatch + 1:]


# Identify only the greeting prefix; extra words can still be Armenian.
def greeting_length(tokens, lowered):
    for greeting in ENGLISH_GREETINGS:
        size = len(greeting)
        if tuple(lowered[:size]) != greeting:
            continue
        if len(tokens) > size and ADDRESSEE.fullmatch(tokens[size]) and lowered[size] not in ARMENIAN_ADDRESS:
            return size + 1
        if len(tokens) == size or greeting not in {("hi",), ("hey",)}:
            return size
    return 0


# Recognize complete English phrases without applying English rules to the rest of a mixed line.
def is_english_literal(tokens):
    lowered = tuple(token.casefold() for token in tokens)
    return bool(tokens) and (lowered in ENGLISH_PHRASES or greeting_length(tokens, lowered) == len(tokens))


# Bypass GPU only when every sentence is already literal or a vetted single word.
def can_skip_model(text):
    for sentence in SENTENCE.finditer(text):
        piece = sentence.group()
        if not LATIN.search(piece):
            continue
        tokens = tuple(match.group() for match in WORD.finditer(piece))
        if is_english_literal(tokens):
            continue
        if len(tokens) == 1 and stem_form(tokens[0], SPELLINGS)[0]:
            continue
        return False
    return True


# Pick contextual candidates only when the surrounding source supports them.
def candidate(tokens, index, current, lowered=None):
    original = tokens[index]
    lowered = lowered if lowered is not None else [one.casefold() for one in tokens]
    word = lowered[index]
    previous = lowered[index - 1] if index else ""
    following = lowered[index + 1] if index + 1 < len(tokens) else ""
    for phrase in ENGLISH_PHRASES:
        for start in range(max(0, index - len(phrase) + 1), index + 1):
            if tuple(lowered[start:start + len(phrase)]) == phrase:
                return original
    if TECH.fullmatch(original) or (original.isupper() and 2 <= len(original) <= 8 and LATIN.search(original)):
        return original
    stem, dash, suffix = original.rpartition("-")
    if dash and suffix in ENDING and (TECH.fullmatch(stem) or stem.casefold() in {"meeting", "email", "deadline", "server"}):
        return stem + "-" + ENDING[suffix]
    # Keep the English form editable when the model chose its Armenian spelling.
    laptop, ending = stem_form(original, LAPTOP)
    if laptop and current.casefold() == laptop + ending:
        return original[:len("laptop")] + ("-" + ending if ending else "")
    if word in NATURAL:
        expected = NATURAL[word]
        return expected.capitalize() if index == 0 and current[:1].isupper() else expected
    if word == "or":
        if previous in {"qani", "kani", "k’ani", "gitem", "gitenq", "asem", "asum", "imaca", "tesa", "kարծում",
                        "tesnum", "իմացա", "տեսա", "քանի", "գիտեմ"}:
            return "որ"
        if previous in {"lav", "vat", "amen", "mek", "mi", "es", "ays", "amenalav", "urax",
                        "վատ", "լավ", "ամեն", "մի", "մեկ"} or following in {"anc", "heto", "arach", "անց"}:
            return "օր"
    if word == "es" and following in {"em", "uzum", "gitem", "sirum", "gnacel", "anem"}:
        return "Ես" if index == 0 else "ես"
    if word == "es" and following in {"or", "pahay", "bary", "bani", "fayly", "namaky", "naxagity"}:
        return "Էս" if index == 0 else "էս"
    # Require a time noun and a compatible predicate before proposing the demonstrative.
    if (word == "es" and index == 0 and following in TIME_PERIODS and len(lowered) >= 3
            and lowered[2] not in RELATIVE_TIME and lowered[-1] in TIME_PREDICATES
            and CLAUSE_MARKERS.isdisjoint(lowered[2:-1])):
        return "Էս"
    # Suggest the demonstrative when a direct command follows an object at the start.
    if word == "es" and index == 0:
        for command in range(2, min(7, len(lowered))):
            if lowered[command] in DIRECT_COMMANDS:
                if CLAUSE_MARKERS.isdisjoint(lowered[1:command]):
                    return "Էս"
                break
    if word == "em" and current.casefold() in {"էմ", "իմ"}:
        return "եմ"
    return None


# Use explicit anchors before aligning edited words, and leave ambiguous spans manual.
def align(source, output):
    # Normalize case and apostrophes for otherwise exact anchors.
    def compact(word):
        return word.casefold().replace("’", "'")
    left = [compact(match.group()) for match in source]
    right = [compact(match.group()) for match in output]
    pairs = {}
    for tag, i, j, a, b in SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
        if tag in {"equal", "replace"} and j - i == b - a:
            pairs.update(zip(range(a, b), range(i, j)))
    return pairs


# Recognize standard date forms and a small set of verified Armenian name spellings.
MONTHS = dict(zip(
    "hunvari petrvari marti aprili mayisi hunisi hulisi ogostosi septemberi hoktemberi noyemberi dektemberi".split(),
    "հունվարի փետրվարի մարտի ապրիլի մայիսի հունիսի հուլիսի օգոստոսի սեպտեմբերի հոկտեմբերի նոյեմբերի դեկտեմբերի".split(),
))
GIVEN_NAMES = {"aram": "Արամ", "karen": "Կարեն", "tigran": "Տիգրան", "vahan": "Վահան", "ani": "Անի",
               "mariam": "Մարիամ", "davit": "Դավիթ", "anna": "Աննա", "sargis": "Սարգիս",
               "lernik": "Լեռնիկ", "garsevan": "Գարսևան", "anahit": "Անահիտ", "hakob": "Հակոբ",
               "lusine": "Լուսինե", "armine": "Արմինե", "levon": "Լևոն", "narek": "Նարեկ",
               "hayk": "Հայկ", "artak": "Արտակ", "gevorg": "Գևորգ", "armen": "Արմեն",
               "julik": "Ջուլիկ", "dzhulik": "Ջուլիկ", "zabel": "Զաբել", "mher": "Մհեր",
               "mane": "Մանե", "vardan": "Վարդան", "shushan": "Շուշան", "seda": "Սեդա",
               "siranush": "Սիրանուշ", "hrant": "Հրանտ", "hripsime": "Հռիփսիմե"}
PATRONYMICS = {"arami": "Արամի", "kareni": "Կարենի", "tigrani": "Տիգրանի", "vahani": "Վահանի",
              "davti": "Դավթի", "davidi": "Դավթի", "sargisi": "Սարգսի", "garsevani": "Գարսևանի",
               "hakobi": "Հակոբի", "levoni": "Լևոնի", "armeni": "Արմենի", "gevorgi": "Գևորգի"}
FAMILY_NAMES = {"sargsyan": "Սարգսյան", "sarkisyan": "Սարգսյան", "hakobyan": "Հակոբյան",
                "petrosyan": "Պետրոսյան", "harutyunyan": "Հարությունյան", "grigoryan": "Գրիգորյան",
                "hunanyan": "Հունանյան", "manukyan": "Մանուկյան", "martirosyan": "Մարտիրոսյան",
                "poghosyan": "Պողոսյան", "hovhannisyan": "Հովհաննիսյան", "hovannisyan": "Հովհաննիսյան"}
DATE_YEAR = re.compile(r"\b([0-9]{4})[ \t]*t\b")
DATE_DAY = re.compile(r"\b(" + "|".join(MONTHS) + r")[ \t]+([1-9]|[12][0-9]|3[01])(?:-in|[ \t]+in)\b", re.I)
FULL_NAME = re.compile(r"\b([A-Z][a-z]+)[ \t]+([A-Z][a-z]+)[ \t]+([A-Z][a-z]+)(?:[ \t]+([yn])\b)?")
ARMENIAN_CONTEXT = re.compile(r"\b(?:barev|tnvel|tsnvel|ashxatum|aprum|gnum|vor|e|em|enq|handipum|handipeci|jan)\b", re.I)
BIRTH = re.compile(r"\b(?:tnvel|tsnvel)[ \t]+e\b", re.I)


# Reuse the word stem matcher for attested names and places rather than listing every inflection.
PLACES = {
    "hayastan": "Հայաստան", "armenia": "Հայաստան", "yerevan": "Երևան", "erevan": "Երևան",
    "tiflis": "Թիֆլիս", "tbilisi": "Թբիլիսի", "gyumri": "Գյումրի", "gumri": "Գյումրի",
    "vanadzor": "Վանաձոր", "dilijan": "Դիլիջան", "sevan": "Սևան", "goris": "Գորիս",
    "kapan": "Կապան", "armavir": "Արմավիր", "abovyan": "Աբովյան", "ashtarak": SPELLINGS["ashtarak"],
    "tashkent": "Տաշքենդ", "tashqent": "Տաշքենդ", "tashkend": "Տաշքենդ",
    "ijevan": "Իջևան", "artashat": "Արտաշատ", "jermuk": "Ջերմուկ", "dzhermuk": "Ջերմուկ",
    "echmiatsin": "Էջմիածին", "echmiadzin": "Էջմիածին", "ejmiatsin": "Էջմիածին",
    "stepanavan": "Ստեփանավան", "sisian": "Սիսիան", "tsaghkadzor": "Ծաղկաձոր",
}
ENGLISH_NAMES = {name.casefold(): name for name in
                 "John Jane Smith Doe Emily Brown Michael Johnson Williams Taylor Wilson Miller Alice Robert Jones David".split()}
ENGLISH_CLAUSE = re.compile(
    r"\b(?:is|are|was|were|lives?|works?|met|visited|yesterday|tomorrow|the|with|from|said|here)\b", re.I
)
ARMENIAN_PROPER = {**GIVEN_NAMES, **PATRONYMICS, **FAMILY_NAMES, **PLACES}

# Protect correctly rendered capitalized names, including their supported inflections.
VERIFIED_PROPER_FORMS = frozenset(
    (stem + suffix).casefold()
    for stem in ARMENIAN_PROPER.values()
    for suffix in ("", *ENDING.values())
)
# Require direct Armenian address or a known Armenian family name for these spellings.
AMBIGUOUS_GIVEN = {"Աննա", "Անի", "Դավիթ", "Մարիամ", "Ջուլիկ"}


# Return a trusted Armenian form, a protected original spelling, or an editable suggestion.
def proper_spelling(token, armenian, english, full_name, addressed):
    if not LATIN.search(token) or ARMENIAN.search(token):
        return None, False
    if english and token[0].isupper():
        return token, True
    foreign, suffix = stem_form(token, ENGLISH_NAMES)
    if foreign and token[0].isupper():
        return foreign + ("-" + suffix if suffix else ""), True
    if not armenian:
        return None, False
    stem, suffix = stem_form(token, ARMENIAN_PROPER)
    if stem:
        return stem + suffix, stem not in AMBIGUOUS_GIVEN or full_name or addressed
    return None, False


# Fix date and verified full-name spans with evidence from both the source and the model output.
def format_written_literals(source, output):
    birth = BIRTH.search(source)
    for year in DATE_YEAR.finditer(source):
        following = source[year.end():].lstrip(" .\t\r\n").split(maxsplit=1)
        month = MONTHS.get(following[0].casefold()) if following else None
        year_text = rf"\b{year[1]}[ \t]*-?[ \t]*(?:թ|t)\.?(?![\w-])"
        if month:
            output = re.sub(rf"{year_text}(?=\s+(?:{month}|{re.escape(following[0])})\b)",
                            f"{year[1]} թ.", output, count=1, flags=re.I)
        elif re.search(r"\b(?:tnvel|tsnvel)[ \t]+e[ \t]*$", source[:year.start()], re.I):
            output = re.sub(rf"(\b(?:ծնվել|տնվել)[ \t]+է[ \t]+){year_text}",
                            lambda match: match[1] + f"{year[1]} թ.", output, count=1, flags=re.I)
    for day in DATE_DAY.finditer(source):
        month = MONTHS[day[1].casefold()]
        output = re.sub(rf"\b(?:{month}|{re.escape(day[1])})([ \t]+){day[2]}(?:-|[ \t]+)?(?:ին|in)\b",
                        f"{month} {day[2]}-ին", output, count=1, flags=re.I)
    if birth:
        output = re.sub(r"\b[Տտ]նվել(?=[ \t]+[էե]\b)", "ծնվել", output, count=1)

    return output


# Join a detached Armenian surname ending only inside the corresponding model sentence.
def format_full_name(clause, output):
    if not ARMENIAN_CONTEXT.search(clause) or ENGLISH_CLAUSE.search(clause):
        return output
    for name in FULL_NAME.finditer(clause):
        first = GIVEN_NAMES.get(name[1].casefold())
        patronymic = PATRONYMICS.get(name[2].casefold())
        family = FAMILY_NAMES.get(name[3].casefold())
        ending = ENDING.get(name[4], "")
        if not (first and patronymic and family and ending):
            continue
        tail = r"(?:[ \t-]*[ըյy])?" if ending == "ը" else r"(?:[ \t-]*[նn])?"
        phrase = r"[ \t]+".join(
            f"(?:{re.escape(written)}|{canonical})"
            for written, canonical in zip(name.groups()[:3], (first, patronymic, family), strict=True)
        )
        output = re.sub(rf"\b{phrase}{tail}\b", f"{first} {patronymic} {family}{ending}", output,
                        count=1, flags=re.I)
    if BIRTH.search(clause) and re.search(r"\bbayc\b", clause, re.I):
        output = re.sub(r"(?<=\w)[ \t]+(?=բայց\b)", ", ", output, count=1)
    return output


# Build word ranges and bind them to a sentence only when both texts align.
def build_suggestions(source, output, remembered=(), dictionary=None):
    output = format_written_literals(source, output)
    source_sentences = [m for m in SENTENCE.finditer(source) if WORD.search(m.group())]
    result_sentences = [m for m in SENTENCE.finditer(output) if WORD.search(m.group())]
    by_sentence = len(source_sentences) == len(result_sentences)
    # Copy clearly standalone English phrases verbatim before building editable word ranges.
    if by_sentence:
        for original, rendered in reversed(list(zip(source_sentences, result_sentences))):
            tokens = tuple(match.group() for match in WORD.finditer(original.group()))
            value = original.group() if is_english_literal(tokens) else format_full_name(original.group(), rendered.group())
            if value != rendered.group():
                output = output[:rendered.start()] + value + output[rendered.end():]
        result_sentences = [m for m in SENTENCE.finditer(output) if WORD.search(m.group())]
    saved = {(row["context"], row["position"], row["original"]): row for row in remembered if row["kind"] != "term"}
    terms = {row["original"]: row for row in remembered if row["kind"] == "term"}
    # Reuse existing saved Latin-to-Armenian proper names when their spellings agree.
    name_rows = {}
    conflicts = set()
    for row in remembered:
        original, replacement = row["original"], row["replacement"]
        if (row["kind"] not in {"change", "term"} or not re.fullmatch(r"[A-Za-z]{4,}", original)
                or not ARMENIAN_WORD.fullmatch(replacement) or not replacement[0].isupper()
                or (row["kind"] == "change" and row["previous"].casefold() != original.casefold())):
            continue
        key = original.casefold()
        if key in name_rows and name_rows[key]["replacement"] != replacement:
            conflicts.add(key)
        name_rows[key] = row
    for key in conflicts:
        name_rows.pop(key)
    # Check dictionary candidates once per word per request, with a bounded suggestion budget.
    dictionary_cache = {}
    auto_count = 0
    source_offsets = [0]
    for char in source:
        source_offsets.append(source_offsets[-1] + (2 if ord(char) > 0xFFFF else 1))
    words = []
    applied = []
    for index, sentence in enumerate(result_sentences):
        original_sentence = source_sentences[index] if by_sentence else None
        original_words = list(WORD.finditer(original_sentence.group())) if original_sentence else []
        target_words = list(WORD.finditer(sentence.group()))
        pairs = align(original_words, target_words)
        tokens = [match.group() for match in original_words]
        lowered = [token.casefold() for token in tokens]
        greeting_end = greeting_length(tokens, lowered)
        context = normalize(original_sentence.group()) if original_sentence else ""
        # Read language and full-name evidence once per sentence before touching individual words.
        armenian = bool(ARMENIAN_CONTEXT.search(context))
        english = not armenian and bool(ENGLISH_CLAUSE.search(context))
        full_name = any(stem_form(token, FAMILY_NAMES)[0] for token in tokens)
        for position, match in enumerate(target_words):
            current = match.group()
            source_position = pairs.get(position)
            original = tokens[source_position] if source_position is not None else None
            start, end = sentence.start() + match.start(), sentence.start() + match.end()
            explicit = saved.get((context, source_position, original)) or terms.get(original)
            named, ending = stem_form(original, name_rows) if original else (None, "")
            suggested = candidate(tokens, source_position, current, lowered) if original is not None else None
            # Check the aligned source and output before applying a trusted contextual spelling.
            letter = None
            if original:
                key = original.casefold()
                previous = lowered[source_position - 1] if source_position else ""
                following = lowered[source_position + 1] if source_position + 1 < len(lowered) else ""
                if (key in {"tnvel", "tsnvel"}
                        and following in {"e", "em", "es", "en", "enq", "eq", "er", "ei", "ein"}
                        and current.casefold() in {"տնվել", "թնվել", "ցնվել", "ծնվել", key}):
                    letter = "ծնվել"
                elif key == "tun" and following in {"em", "gnum", "gnac", "gnal", "gnanq"}:
                    letter = "տուն"
                elif key in {"tiv", "thiv"} and (previous in {"mi", "mek"} or following == "asa"):
                    letter = "թիվ"
                elif key in {"tox", "togh"}:
                    if following in {"ga", "gna", "ani", "asi"}:
                        letter = "թող"
                    elif previous in {"mi", "mek"} and set(lowered[:source_position]) & {"grir", "gri", "grelu", "karda"}:
                        letter = "տող"
                    elif current.casefold() in {"տող", "թող"}:
                        suggested = "թող" if current.casefold() == "տող" else "տող"
                # Match the complete loan phrase and keep unrelated English uses of "fast" intact.
                elif key == "fast" and stem_form(following, FOOD)[0] and current.casefold() in {"fast", "ֆաստ", "ֆասթ"}:
                    letter = "ֆասթ"
                elif previous == "fast" and current.casefold().startswith(("fud", "food", "ֆուտ")):
                    food, ending = stem_form(original, FOOD)
                    if food:
                        letter = food + ending
                # Correct an Armenian use of "brending" while leaving genuine "branding" literal.
                elif key.startswith("brending") and current.casefold().startswith("brending"):
                    branding, ending = stem_form(original, BRANDING)
                    if branding and (previous == "haykakan" or (armenian and ending)):
                        letter = branding + ending
                if source_position == 0 and (current[:1].isupper() or original[:1].isupper()):
                    letter = letter.capitalize() if letter else None
                    suggested = suggested.capitalize() if suggested and key in {"tox", "togh"} else suggested
            # Resolve names through the same aligned word and correction metadata as ordinary spelling.
            proper, certain = (proper_spelling(original, armenian, english, full_name,
                                               previous == "barev" or following == "jan")
                               if original else (None, False))
            # Keep ordinary towers lowercase within a sentence and capitalize the city only with evidence.
            if original and not english and key.startswith("ashtarak"):
                city, suffix = stem_form(original, PLACES)
                if city == SPELLINGS["ashtarak"]:
                    if previous in ASHTARAK_NOUN:
                        proper, certain = city.lower() + suffix, True
                    elif (len(tokens) == 1 or original[0].isupper()
                          or not ASHTARAK_PLACE.isdisjoint(lowered[max(0, source_position - 4):source_position])):
                        proper, certain = city + suffix, True
                    else:
                        proper, certain = None, False
            # Keep a separate source article if the paired full-name formatter already joined it.
            if proper and following in {"y", "n"} and current == proper + ENDING[following]:
                proper = current
            if proper and not certain and proper != current:
                suggested = proper
            remembered_id = None
            automatic = None
            trusted = None
            # Exact preferences win; a learned proper name can also apply to its supported inflections.
            reusable = explicit and (explicit["kind"] == "term" or current.casefold() in
                                     {explicit["previous"].casefold(), explicit["replacement"].casefold()})
            if reusable:
                row = explicit
                suggested = None
                if row["kind"] != "accept" and current != row["replacement"]:
                    remembered_id = row["id"]
                    applied.append(row["id"])
                    current = row["replacement"]
                elif row["kind"] == "accept":
                    remembered_id = row["id"]
            elif named and not explicit:
                desired = named["replacement"] + ending
                suggested = None
                if current != desired:
                    current = desired
                    remembered_id = named["id"]
                    applied.append(named["id"])
            elif proper and certain and not explicit and source_position >= greeting_end:
                if current != proper:
                    automatic, current = current, proper
                    auto_count += 1
                suggested = None
            elif letter and not explicit and source_position >= greeting_end:
                if current != letter:
                    automatic, current = current, letter
                    auto_count += 1
                suggested = None
            elif not explicit and source_position is not None and source_position < greeting_end:
                # Restore the greeting itself even when the Armenian clause shares its sentence.
                if current != original:
                    automatic, current = current, original
                    auto_count += 1
                suggested = None
            elif original and not explicit and not english and not ARMENIAN.search(original):
                trusted, suffix = stem_form(original, SPELLINGS)
                # The ambiguous tower/city spelling was already considered with its context above.
                if trusted and trusted != SPELLINGS["ashtarak"]:
                    desired = trusted + suffix
                    # Keep common nouns lowercase in the middle unless the source used a capital.
                    if not trusted[0].isupper() and (original[0].isupper() or (source_position == 0 and current[:1].isupper())):
                        desired = desired.capitalize()
                    if current != desired:
                        automatic, current = current, desired
                        auto_count += 1
                    suggested = None
            # Let unknown or ambiguous spellings remain editable; only unique substitutions with source evidence auto-apply.
            if (not suggested and not remembered_id and not automatic and not explicit and not named
                    and not trusted and not certain and dictionary and ARMENIAN_WORD.fullmatch(current)
                    and not (current[0].isupper() and current.casefold() in VERIFIED_PROPER_FORMS)
                    and original and 3 <= len(current) <= 18):
                if current not in dictionary_cache and len(dictionary_cache) < 24:
                    dictionary_cache[current] = orthography(current, dictionary)
                alternative, unique = dictionary_cache.get(current, (None, False))
                if alternative and LATIN.search(original) and not ARMENIAN.search(original):
                    from armtype.transliteration.rules import transliterate

                    source_spelling = transliterate(original).casefold()
                    if source_spelling != current.casefold():
                        if unique and source_spelling == alternative.casefold():
                            automatic, current = current, alternative
                            auto_count += 1
                        else:
                            suggested = alternative
                else:
                    suggested = alternative
            source_word = original_words[source_position] if source_position is not None else None
            words.append({"start": start, "end": end, "current": current, "original": original,
                          "context": context, "position": source_position, "suggestion": suggested if suggested and suggested != current else None,
                          "sourceStart": source_offsets[original_sentence.start() + source_word.start()] if source_word else None,
                          "sourceEnd": source_offsets[original_sentence.start() + source_word.end()] if source_word else None,
                          "remembered": remembered_id, "automatic": automatic})
    # Apply remembered changes once, then translate all word offsets to UTF-16.
    parts = []
    cursor = 0
    offset = 0
    for word in words:
        fragment = output[cursor:word["start"]]
        parts.extend((fragment, word["current"]))
        offset += utf16_length(fragment)
        cursor = word["end"]
        word["start"] = offset
        offset += utf16_length(word["current"])
        word["end"] = offset
    parts.append(output[cursor:])
    return {"text": "".join(parts), "words": words, "applied": applied, "auto_count": auto_count}

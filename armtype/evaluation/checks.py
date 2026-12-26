"""Small checks for metric failure modes; executed on Modal's CPU."""

from armtype.data.benchmark import build_cases
from armtype.evaluation.metrics import alignment, evaluate
from armtype.transliteration.rules import transliterate


# Exercise known scoring failure modes so diagnostic measures catch edits and missing outputs.
def run_checks():
    cases = build_cases()
    # Perfect output must score perfectly in every category.
    perfect = evaluate(cases, {c['id']: c['target'] for c in cases})
    assert perfect['overall']['cer'] == 0
    assert perfect['overall']['sentence_exact'] == 1
    assert perfect['overall']['protected_tokens_exact'] == 1
    assert perfect['overall']['ambiguity_accuracy'] == 1
    # Identity must not receive credit for converting Armenian.
    identity = evaluate(cases, {c['id']: c['input'] for c in cases})
    assert identity['by_category']['ordinary']['sentence_exact'] == 0
    assert identity['by_category']['english']['english_unchanged'] == 1
    assert identity['by_category']['ambiguity']['ambiguity_accuracy'] == 0
    # Added prefix must not shift preservation annotations or focus words.
    mixed = next(c for c in cases if c['category'] == 'mixed')
    shifted = evaluate([mixed], {mixed['id']: 'ավել ' + mixed['target']})
    assert shifted['overall']['protected_tokens_exact'] == 1
    assert shifted['overall']['sentence_exact'] == 0
    # Check that altered and removed English words lose preservation credit.
    damaged = evaluate([mixed], {mixed['id']: mixed['target'].replace('meeting', 'meetingX')})
    assert damaged['overall']['protected_tokens_exact'] == 0
    removed = evaluate([mixed], {mixed['id']: mixed['target'].replace('meeting ', '')})
    assert removed['overall']['protected_tokens_exact'] == 0
    # Exercise insertion, deletion and substitution so each counts once.
    assert alignment('abc', 'axbc')[0] == 1
    assert alignment('abc', 'ac')[0] == 1
    assert alignment('abc', 'adc')[0] == 1
    # Verify that incomplete predictions are rejected to avoid a misleading aggregate score.
    try:
        evaluate(cases, {})
    except ValueError:
        pass
    else:
        raise AssertionError('Missing predictions were accepted')
    # Baseline is context-free: both readings get the same spelling.
    assert transliterate('lav or e') == 'Լավ որ է'
    assert transliterate('gitem or galis es') == 'Գիտեմ որ գալիս ես'
    return {"status": "passed", "checks": ["perfect-output", "identity-control",
            "token-insertion", "damaged-English-token", "deleted-English-token",
            "edit-distance", "missing-predictions", "context-free-or"]}

# Keep these release probes separate from the frozen historical benchmark.
def release_cases():
    fixtures = (
        ("day", "lav or e", "Լավ օր է"),
        ("conjunction", "gitem or galis es", "Գիտեմ որ գալիս ես"),
        ("cause", "chenq galis qani or andzrev e", "Չենք գալիս քանի որ անձրև է"),
        ("pronoun", "du asa es kanjatem", "Դու ասա ես կանջատեմ"),
        ("demonstrative", "es fayly baci", "Էս ֆայլը բացի"),
        ("mixed", "es sirum em Deep Learning", "Ես սիրում եմ Deep Learning"),
        ("english", "yes or no", "yes or no"),
        ("command", "git pull", "git pull"),
        ("identifier", "bacir user_dev_v2-i fayly", "Բացիր user_dev_v2-ի ֆայլը"),
        ("version", "nshel em v2", "Նշել եմ v2"),
        ("url", "nayi https://armtype.example/a?x=1", "Նայի https://armtype.example/a?x=1"),
        ("email", "grir dev@example.org-in", "Գրիր dev@example.org-ին"),
        ("armenian", "Ես արդեն գրել եմ սա։", "Ես արդեն գրել եմ սա։"),
        ("multiline", "barev!\n\nlav es?", "Բարև!\n\nԼավ ես?"),
        ("margins", "  barev! \r\nlav es?  ", "  Բարև! \r\nԼավ ես?  "),
    )
    return [{"id": name, "input": source, "target": target} for name, source, target in fixtures]


# Exercise formatting and truncation using a deterministic decoder instead of model weights.
def check_conversion(convert_texts):
    responses = {
        "barev!": ("Բարև!", True, 12), "lav es?": ("Լավ ես?", True, 12),
        "grirՍա արդեն հայերեն է": ("կրկնվող", False, 896), "grir": ("Գրիր", True, 12),
        "long line": ("կիսատ", False, 896), "noՏեքստ": ("կիսատ", False, 896),
        "no": ("կիսատ կրկին", False, 896),
    }
    calls = []

    # Record calls to verify unchanged Armenian never enters generation.
    def decode(segments):
        calls.extend(segments)
        return [responses[segment] for segment in segments]

    # Verify preservation, a successful retry and two cases of safe fallback.
    originals = ["Ես արդեն գրել եմ սա։", "  barev! \r\n\r\nlav es?  ", "grirՍա արդեն հայերեն է",
                 "barev!\nlong line", "noՏեքստ"]
    output = convert_texts(originals, decode)
    assert output[0]["text"] == originals[0] and output[0]["finish_reason"] == "passthrough"
    assert output[1]["text"] == "  Բարև! \r\n\r\nԼավ ես?  " and not output[1]["truncated"]
    assert output[2]["text"] == "Գրիր Սա արդեն հայերեն է" and output[2]["retried"] and not output[2]["truncated"]
    assert output[3]["text"] == originals[3] and output[3]["truncated"] and not output[3]["retried"]
    assert output[4]["text"] == originals[4] and output[4]["truncated"] and output[4]["retried"]
    assert calls == ["barev!", "lav es?", "grirՍա արդեն հայերեն է", "barev!", "long line", "noՏեքստ",
                     "grir", "no"]
    return ["armenian-passthrough", "multiline-layout", "successful-bounded-retry",
            "keep-original-on-incomplete", "keep-original-on-failed-retry"]

# Verify preservation and rejection behavior with a deterministic conversion stub.
def check_armenian_preservation(protect):
    # Simulate literal corruption, a clean separator retry, a correct marker and a duplicate marker.
    replies = {
        "asir: Բարև": "Ասիր: Ամար",
        "asir:": "Ասիր:",
        " Բարև": " Բարև",
        "gri «Հայերեն» aystex": "Գրի «Հայրեն» այստեղ",
        "gri «ZZARMKEEP00_908» aystex": "Գրի «ZZARMKEEP00_908» այստեղ",
        "es սիրում եմ Roman": "Ես ներում եմ Roman",
        "es ZZARMKEEP00_908 Roman": "Ես ZZARMKEEP00_908 ZZARMKEEP00_908 Roman",
        "es արդեն գրել em": "Ես արդեն գրել եմ",
        "lav or e": "Լավ որ է",
    }
    calls = []

    # Keep a record of the requested segments so unchanged paths can be checked.
    def convert(texts):
        calls.extend(texts)
        return [{"text": replies[text], "finish_reason": "eos", "truncated": False,
                 "generated_tokens": 12, "retried": False} for text in texts]

    # Compare literal copying, inline restoration, safe failure and unchanged successful results.
    source = ["asir: Բարև", "gri «Հայերեն» aystex", "es սիրում եմ Roman", "es արդեն գրել em", "lav or e"]
    results = protect(source, convert)
    assert results[0]["text"] == "Ասիր: Բարև" and results[0]["retried"]
    assert results[1]["text"] == "Գրի «Հայերեն» այստեղ" and results[1]["retried"]
    assert results[2]["text"] == source[2] and results[2]["finish_reason"] == "preservation_failed"
    assert results[3]["text"] == "Ես արդեն գրել եմ" and not results[3]["retried"]
    assert results[4]["text"] == "Լավ որ է" and not results[4]["retried"]
    assert calls == source + ["asir:", " Բարև", "gri «ZZARMKEEP00_908» aystex", "es ZZARMKEEP00_908 Roman"]
    return ["written-armenian-after-punctuation", "verified-inline-markers", "duplicate-marker-rejected",
            "already-copied-armenian", "latin-only-unchanged"]


# Test the targeted suggestions independently from model inference or any frozen dataset.
def check_word_suggestions():
    from armtype.transliteration.suggestions import build_suggestions, can_skip_model, one_edit

    # Cover known error families with newly authored examples and contrasting correct cases.
    examples = [
        ("lav or e", "Լավ որ է", ["օր"]),
        ("gitem or galis es", "Գիտեմ, օր գալիս ես", ["որ"]),
        ("yes or no", "յես որ նո", []),
        ("qani or gitem", "Քանի օր գիտեմ", ["որ"]),
        ("mek or anc", "Մեկ որ անց", ["օր"]),
        ("lav or e", "Լավ օր է", []),
        ("gitem or galis es", "Գիտեմ, որ գալիս ես", []),
        ("yes or no", "yes or no", []),
        ("es sirum em Deep Learning", "Ես սիրում եմ Դիփ Լեռնինգ", ["Deep", "Learning"]),
        ("user_dev stugi", "յուսեր դև ստուգի", []),
        ("user_dev stugi", "յուսերդև ստուգի", ["user_dev"]),
        ("v2 stugi", "վ2 ստուգի", ["v2"]),
        ("meeting-in kmianas", "միթինգին կմիանաս", ["meeting-ին"]),
        ("es fayly baci", "Ես fayl-ը բացի", ["Էս", "ֆայլը"]),
        ("nyuterum gri", "Նյութերուն գրի", ["Նյութերում"]),
        ("tvyal dasynntaci masin", "տվյալ դասյնթացի մասին", ["դասընթացի"]),
        ("barev", "Բարև", []),
    ]
    for source, output, expected in examples:
        actual = [word["suggestion"] for word in build_suggestions(source, output)["words"] if word["suggestion"]]
        assert actual == expected, (source, output, actual, expected)
    preserved = build_suggestions("Yes or No.", "Ես որ Նո։")
    assert preserved["text"] == "Yes or No."

    # Verify that clear English greetings retain original case and punctuation in mixed text.
    greetings = [
        ("hello Jorj. Ashtaraky gexecic qaxaq e", "Հելլո Jorj. Ashtarak-ը գեխեցից քախաք է",
         "hello Jorj. Աշտարակը գեղեցիկ քաղաք է"),
        ("Hello, Anna! bari or", "Հելլո, Աննա՛։ Բարի օր", "Hello, Anna! Բարի օր"),
        ("Hi David, es qaxaq em gnum", "Հի Դավիդ, ես քախաք եմ գնում", "Hi David, ես քաղաք եմ գնում"),
        ("hello axper", "Հելլո ախպեր", "hello ախպեր"),
        ("good morning Sam", "Գուդ մորնինգ Սամ", "good morning Sam"),
        ("hi karas gal", "հի կարաս գալ", "հի կարաս գալ"),
        ("aysor lav or e", "Այսօր լավ օր է", "Այսօր լավ օր է"),
    ]
    for source, output, expected in greetings:
        assert build_suggestions(source, output)["text"] == expected, source
    assert can_skip_model("Hello, Jorj!")
    assert not can_skip_model("hello Jorj. Ashtaraky gexecic qaxaq e")
    assert not can_skip_model("Hi David, es qaxaq em gnum")

    # Contrast direct commands with a first-person statement that contains a command.
    commands = [
        ("es verdron aystexic vercreq", "Ես Վերդրոն այստեխից վերցրեք", "Ես վեդրոն այստեղից վերցրեք", "Էս"),
        ("es vedron aystexic vercreq", "Ես Վեդրոն այստեղից վերցրեք", "Ես վեդրոն այստեղից վերցրեք", "Էս"),
        ("es girqy vercreq", "Ես գիրքը վերցրեք", "Ես գիրքը վերցրեք", "Էս"),
        ("es girqy vercreq", "Էս գիրքը վերցրեք", "Էս գիրքը վերցրեք", None),
        ("es girqy tar tun", "Ես գիրքը տար տուն", "Ես գիրքը տար տուն", "Էս"),
        ("es girqy tareq tun", "Ես գիրքը տարեք տուն", "Ես գիրքը տարեք տուն", "Էս"),
        ("es girqy tarek tun", "Ես գիրքը տարեք տուն", "Ես գիրքը տարեք տուն", "Էս"),
        ("es uzum em vor vercreq", "Ես ուզում եմ, որ վերցրեք", "Ես ուզում եմ, որ վերցրեք", None),
        ("es uzum em vor girqy tareq tun", "Ես ուզում եմ, որ գիրքը տարեք տուն", "Ես ուզում եմ, որ գիրքը տարեք տուն", None),
        ("es nran asaci vor vercreq", "Ես նրան ասացի, որ վերցրեք", "Ես նրան ասացի, որ վերցրեք", None),
        ("es vedron em vercnum", "Ես վեդրոն եմ վերցնում", "Ես վեդրոն եմ վերցնում", None),
    ]
    for source, output, expected, first_suggestion in commands:
        result = build_suggestions(source, output)
        assert result["text"] == expected and result["words"][0]["suggestion"] == first_suggestion, source

    # Distinguish a demonstrative time phrase from a first-person time expression.
    periods = [
        ("es tari shat lav tari er", "Ես տարի շատ լավ տարի էր", "Էս"),
        ("es amisy lav ancav", "Ես ամիսը լավ անցավ", "Էս"),
        ("es shabat shat hetaqrqir e", "Ես շաբաթ շատ հետաքրքիր է", "Էս"),
        ("es tari shat lav tari er", "Էս տարի շատ լավ տարի էր", None),
        ("es tari anc kveradarnam", "Ես տարի անց կվերադառնամ", None),
        ("es mi tari ashxateci", "Ես մի տարի աշխատեցի", None),
        ("es tari araj asum ei vor lava", "Ես տարի առաջ ասում էի, որ լավ է", None),
    ]
    for source, output, expected in periods:
        result = build_suggestions(source, output)
        assert result["text"] == output and result["words"][0]["suggestion"] == expected, source

    # Ensure one private confirmation affects only the exact source context and occurrence.
    choice = {"id": 3, "kind": "change", "context": "lav or e", "position": 1, "original": "or",
              "previous": "որ", "replacement": "օր"}
    result = build_suggestions("lav or e\ngitem or galis es", "😊 Լավ որ է\nԳիտեմ որ գալիս ես", [choice])
    words = [word for word in result["words"] if word["original"] == "or"]
    assert result["text"] == "😊 Լավ օր է\nԳիտեմ որ գալիս ես" and result["applied"] == [3]
    assert words[0]["start"] == 7 and words[0]["remembered"] == 3 and words[1]["remembered"] is None
    acceptance = {**choice, "kind": "accept", "replacement": "որ"}
    result = build_suggestions("lav or e", "Լավ որ է", [acceptance])
    assert result["text"] == "Լավ որ է" and result["words"][1]["suggestion"] is None
    # Test reported spellings, added endings, and the first-use fast path without a saved choice.
    spelling_examples = [
        ("Ashtarak", "Ashtarak", "Աշտարակ"),
        ("ashtarak", "ashtarak", "Աշտարակ"),
        ("ari gnanq Ashtarak", "Արի գնանք Ashtarak", "Արի գնանք Աշտարակ"),
        ("Ashtaraky gexecik qaxaq e", "Ashtarak-ը գեխեցիկ քախաք է", "Աշտարակը գեղեցիկ քաղաք է"),
        ("es qaxaq em gnum", "Ես քախաք եմ գնում", "Ես քաղաք եմ գնում"),
        ("qaghaq kgas im het", "Քաղաք կգաս իմ հետ", "Քաղաք կգաս իմ հետ"),
        ("uzum em xosel", "Ուզում եմ ղոսել", "Ուզում եմ խոսել"),
        ("gnum em qaxaqum", "Գնում եմ քախաքում", "Գնում եմ քաղաքում"),
        ("Բարև", "Բարև", "Բարև"),
    ]
    for source, output, expected in spelling_examples:
        result = build_suggestions(source, output)
        assert result["text"] == expected, (source, result["text"], expected)
    assert can_skip_model("Ashtarak\nyes or no\nԲարև")
    assert not can_skip_model("ari gnanq Ashtarak")
    assert not can_skip_model("or")
    assert one_edit("աբգ", "աբդ") and one_edit("աբգ", "ագբ") and not one_edit("աբգ", "ադզ")

    # Confirm existing name corrections work across clauses and explicit terms keep the chosen spelling.
    name = {**choice, "id": 4, "context": "gnum em Aparan", "position": 2, "original": "Aparan",
            "previous": "Aparan", "replacement": "Ապարան"}
    result = build_suggestions("ari gnank aparany", "Արի գնանք Aparan-ը", [name])
    assert result["text"] == "Արի գնանք Ապարանը" and result["applied"] == [4]
    pinned = {**name, "kind": "term", "id": 5, "context": "", "position": -1,
              "original": "DevRoom", "previous": "DevRoom", "replacement": "ԴևՌում"}
    assert build_suggestions("ari gnank DevRoom", "Արի գնանք DevRoom", [pinned])["text"].endswith("ԴևՌում")

    # Isolate the policy for certified dictionary words and uncertain alternatives.
    class Dictionary:
        # Leave existing valid alternatives untouched.
        def lookup(self, word):
            return word in {"որը", "որ"}

        # Offer two similar spellings for an intentionally ambiguous input.
        def suggest(self, word):
            if word == "սարա":
                return iter(("սար", "սարք"))
            return iter(())

    dictionary = Dictionary()
    result = build_suggestions("sarra", "սարա", dictionary=dictionary)
    assert result["text"] == "սարա" and result["words"][0]["suggestion"] == "սար" and result["auto_count"] == 0
    result = build_suggestions("or", "որ", dictionary=dictionary)
    assert result["text"] == "որ" and result["words"][0]["suggestion"] is None
    # Contrast the Armenian loan phrases and common noun with protected English and proper-name uses.
    contrasts = (
        ("tesa bardzr ashtarak", "Տեսա բարձր աշտարակ", "Տեսա բարձր աշտարակ"),
        ("bardzr ashtarakum em", "Բարձր Աշտարակում եմ", "Բարձր աշտարակում եմ"),
        ("gnum em ashtarak", "Գնում եմ աշտարակ", "Գնում եմ Աշտարակ"),
        ("ayd grarumy fast fudi masin e", "Այդ գրառումը fast ֆուդի մասին է", "Այդ գրառումը ֆասթ ֆուդի մասին է"),
        ("es uzum em fast fudy pordzel", "Ես ուզում եմ fast food փորձել", "Ես ուզում եմ ֆասթ ֆուդը փորձել"),
        ("aysor fast delivery ka", "Այսօր fast delivery կա", "Այսօր fast delivery կա"),
        ("haykakan brendingy poxel en", "Հայկական brending-ը փոխել են", "Հայկական բրենդինգը փոխել են"),
        ("es aysor branding review unem", "Ես այսօր branding review ունեմ", "Ես այսօր branding review ունեմ"),
        ("We work in branding and fast food.", "We work in branding and fast food.", "We work in branding and fast food."),
    )
    for original, raw, expected in contrasts:
        assert build_suggestions(original, raw)["text"] == expected, original

    # Offer the Latin spelling with the correct ending and leave the output ready for user choice.
    for original, raw, expected in (
        ("sa im laptop e", "Սա իմ լապտոպ է", "laptop"),
        ("es im Laptop-ov ashxatum em", "Ես իմ Լապտոպով աշխատում եմ", "Laptop-ով"),
        ("es im laptopov ashxatum em", "Ես իմ լապտոպով աշխատում եմ", "laptop-ով"),
    ):
        result = build_suggestions(original, raw)
        assert result["text"] == raw and any(w["suggestion"] == expected for w in result["words"]), original

    # Reject dictionary alternatives when the Latin source already agrees with the model.
    class ConfusableDictionary:
        # Treat both probe words as unknown to exercise the suggestion path.
        def lookup(self, _word):
            return False

        # Supply the same misleading nearby words observed with the live dictionary.
        def suggest(self, word):
            return iter({"ասա": ("սա",), "ֆուդի": ("ֆոնդի",)}.get(word, ()))

    for original, raw in (("asa", "ասա"), ("ֆասթ fudi masin", "ֆասթ ֆուդի մասին")):
        result = build_suggestions(original, raw, dictionary=ConfusableDictionary())
        assert result["text"] == raw and all(not w["suggestion"] for w in result["words"]), original
    result = build_suggestions("sa im laptop e", "Սա իմ laptop է")
    assert not any(w["suggestion"] for w in result["words"])

    return {"context_examples": len(examples) + len(greetings) + len(commands) + len(periods), "memory_examples": 4,
            "spelling_examples": len(spelling_examples) + 2, "loan_and_city_checks": len(contrasts) + 6}


# Check the two Chrome examples and preserve unrelated words and numeric punctuation.
def check_dictation_text():
    from armtype.dictation.fastconformer import format_dictation

    examples = (
        ("Այսօր լավ օր է,երեկոյան գնալու եմ աշտարակ։", "Այսօր լավ օր է, երեկոյան գնալու եմ Աշտարակ։"),
        ("Այսօր գիթաբում կբացեմ նախագիծ և փայթնով կգրեմ կոդ։",
         "Այսօր GitHub-ում կբացեմ նախագիծ և Python-ով կգրեմ կոդ։"),
        ("Գիտհաբից ներբեռնեցի,փայթոնով կկարդամ։", "GitHub-ից ներբեռնեցի, Python-ով կկարդամ։"),
        ("տեսա բարձր աշտարակ, գիթամթյայն և պայթյուն։", "տեսա բարձր աշտարակ, գիթամթյայն և պայթյուն։"),
        ("Արժեքը 3,14 է։ GitHub-ում արդեն կա։", "Արժեքը 3,14 է։ GitHub-ում արդեն կա։"),
    )
    for source, expected in examples:
        assert format_dictation(source) == expected, source
    return len(examples)


# Exercise Armenian dates, names and contextual տ/թ without converting English literals or codes.
def check_written_names_dates_and_t():
    from armtype.transliteration.suggestions import build_suggestions

    examples = (
        ("Aram Kareni Sargsyan y tnvel e 1995t\nogostosi 3 in",
         "Aram Kareni Sargsyan ը տնվել է 1995-թ\nօգոստոսի 3 ին",
         "Արամ Կարենի Սարգսյանը ծնվել է 1995 թ.\nօգոստոսի 3-ին"),
        ("Ani Vahani Hakobyan y tnvel e 2001 t marti 15-in",
         "Ani Vahani Hakobyan-ը ծնվել է 2001 թ. մարտի 15-ին",
         "Անի Վահանի Հակոբյանը ծնվել է 2001 թ. մարտի 15-ին"),
        ("John Smith is here, serial 1995T.", "John Smith is here, serial 1995T.", "John Smith is here, serial 1995T."),
        ("I met Aram Kareni Sargsyan yesterday.", "I met Aram Kareni Sargsyan yesterday.", "I met Aram Kareni Sargsyan yesterday."),
        ("user_dev 1995t", "user_dev 1995t", "user_dev 1995t"),
        ("tnvel e 1995t", "տնվել է 1995թ", "ծնվել է 1995 թ."),
        ("tun em gnum", "Թուն եմ գնում", "Տուն եմ գնում"),
        ("mi tiv asa", "Մի տիվ ասա", "Մի թիվ ասա"),
        ("grir mi tox", "Գրիր մի թող", "Գրիր մի տող"),
        ("tox ga", "Տող գա", "Թող գա"),
    )
    for source, prediction, expected in examples:
        result = build_suggestions(source, prediction)
        assert result["text"] == expected, (source, result["text"], expected)
    result = build_suggestions("tox", "Տող")
    assert result["words"][0]["suggestion"] == "Թող"
    return len(examples) + 1


# Verify new names, attached and hyphenated endings, and English names in both languages.
def check_generalized_proper_names():
    from armtype.transliteration.suggestions import build_suggestions

    examples = (
        ("Lernik Garsevani Hunanyany tnvel e Tiflisum bayc ir mnacat kyanqy aprel e Hayastanum",
         "Lernik Garsevan-ի Հունանյանը ծնվել է Tiflisum բայց իր մնացած կյանքը ապրել է Hayastanum",
         "Լեռնիկ Գարսևանի Հունանյանը ծնվել է Թիֆլիսում, բայց իր մնացած կյանքը ապրել է Հայաստանում"),
        ("Vahany gnum e Gyumriic Vanadzorum ashxatelu",
         "Vahany գնում է Gyumriic Vanadzorum աշխատելու",
         "Վահանը գնում է Գյումրիից Վանաձորում աշխատելու"),
        ("Anahit Davti Petrosyany aprum e Dilijanum",
         "Anahit Davti Petrosyany ապրում է Dilijanum",
         "Անահիտ Դավթի Պետրոսյանը ապրում է Դիլիջանում"),
        ("Garsevani axpery gnum e Hayastanic Tiflis",
         "Garsevan-ի ախպերը գնում է Hayastanic Tiflis",
         "Գարսևանի ախպերը գնում է Հայաստանից Թիֆլիս"),
        ("Tigrani tuny Hayastani mas e", "Tigrani տունը Hayastani մաս է", "Տիգրանի տունը Հայաստանի մաս է"),
        ("Sargisov gnum enq Goris-um", "Sargisov գնում ենք Goris-um", "Սարգիսով գնում ենք Գորիսում"),
        ("aysor handipum em John Smith-in", "Այսօր հանդիպում եմ Ջոն Սմիթ-ին", "Այսօր հանդիպում եմ John Smith-ին"),
        ("Emily Brown lives in Yerevan.", "Էմիլի Բրաուն lives in Երևան.", "Emily Brown lives in Yerevan."),
        ("John met Anna in Armenia.", "Ջոն met Աննա in Հայաստան.", "John met Anna in Armenia."),
        ("Anna aprum e Yerevanum", "Anna ապրում է Yerevanum", "Anna ապրում է Երևանում"),
        ("barev Julik im anuny Sargis e es tnvel em tashkentum haykakan yntaniqum es shat em sirum titernerin",
         "Բարև Julik իմ Անունը Սարգիս է ես տնվել եմ թաշկենտում հայկական ընթանիքում ես շատ եմ սիրում տիտերներին",
         "Բարև Ջուլիկ իմ անունը Սարգիս է ես ծնվել եմ Տաշքենդում հայկական ընտանիքում ես շատ եմ սիրում թիթեռներին"),
        ("barev Zabel jan es aprum em Ijevanum", "Բարև Zabel ջան ես ապրում եմ Ijevanum",
         "Բարև Զաբել ջան ես ապրում եմ Իջևանում"),
        ("Mherov gnum enq Artashatic Echmiatsin", "Mհերով գնում ենք Artashat-ից Echmiacin",
         "Մհերով գնում ենք Արտաշատից Էջմիածին"),
        ("Manein tesel em Jermukum", "Manein տեսել եմ Jermuuku-ում", "Մանեին տեսել եմ Ջերմուկում"),
        ("Vardany ashxatum e Tashqent-um", "Vardany աշխատում է Tashqent-um", "Վարդանը աշխատում է Տաշքենդում"),
        ("Hranty tnvel er Tsaghkadzorum", "Hranty տնվել էր Tsaghkadzorum", "Հրանտը ծնվել էր Ծաղկաձորում"),
        ("im entaniqi het tesel em thitherner", "Իմ ենթանիքի հետ տեսել եմ թիթերներ",
         "Իմ ընտանիքի հետ տեսել եմ թիթեռներ"),
        ("Julik met Rachel in Tashkent.", "Ջուլիկ met Ռեյչել in Տաշքենդ.", "Julik met Rachel in Tashkent."),
        ("Hello Julik, I work with Rachel.", "Հելո Ջուլիկ, I work with Ռեյչել.",
         "Hello Julik, I work with Rachel."),
        ("aysor handipum em Emily Brown-in Ijevanum", "Այսօր հանդիպում եմ Էմիլի Բրաուն-ին Ijevanum",
         "Այսօր հանդիպում եմ Emily Brown-ին Իջևանում"),
    )
    for source, prediction, expected in examples:
        result = build_suggestions(source, prediction)
        assert result["text"] == expected, (source, result["text"], expected)
    ambiguous = build_suggestions("Anna aprum e Yerevanum", "Anna ապրում է Yerevanum")
    assert ambiguous["words"][0]["suggestion"] == "Աննա"
    # Keep the second possible spelling available without altering the rendered name.
    ambiguous = build_suggestions("Julik aprum e Ijevanum", "Julik ապրում է Ijevanum")
    assert ambiguous["text"] == "Julik ապրում է Իջևանում"
    assert ambiguous["words"][0]["suggestion"] == "Ջուլիկ"
    return len(examples) + 2

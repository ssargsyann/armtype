"""Assistant-authored diagnostic cases; never use these examples for training.

The source contains small review fixtures, not a downloaded corpus. Materialized
JSONL, manifests and predictions are written only inside the Modal Volume.
This is diagnostic-v1, NOT an independent human-written final test set.
"""

from collections import Counter
import hashlib
import json


# Pin the case distribution so accidental fixture changes fail validation.
VERSION = "diagnostic-v1"
EXPECTED_COUNTS = {"ordinary": 80, "ambiguity": 50, "mixed": 50, "english": 20}

# input | target; no terminal punctuation is inferred in this initial fixture.
ORDINARY = """
barev|Բարև
inchpes es|Ինչպես ես
lav em|Լավ եմ
shnorhakal em|Շնորհակալ եմ
du inch es anum|Դու ինչ ես անում
yes tun em gnum|Ես տուն եմ գնում
menq dasi enq|Մենք դասի ենք
na hima ashxatum e|Նա հիմա աշխատում է
aysor shat tsurt e|Այսօր շատ ցուրտ է
vaghy khandipenq|Վաղը կհանդիպենք
mi qich spasir|Մի քիչ սպասիր
karogh es ognel|Կարող ես օգնել
es chem haskanum|Ես չեմ հասկանում
eli mi angam asa|Էլի մի անգամ ասա
sa im girqn e|Սա իմ գիրքն է
girqy sexanin e|Գիրքը սեղանին է
bacir dury|Բացիր դուռը
pakir patuhany|Փակիր պատուհանը
jur es uzum|Ջուր ես ուզում
surj khmes|Սուրճ կխմես
yes teyi em spasum|Ես թեյի եմ սպասում
ari miasin gnank|Արի միասին գնանք
vor jamyin gas|Որ ժամին գաս
es erek zangel em|Ես երեկ զանգել եմ
qez namak em grel|Քեզ նամակ եմ գրել
namaky stacel es|Նամակը ստացել ես
dasery sksvel en|Դասերը սկսվել են
dasn avartvel e|Դասն ավարտվել է
petq e kardal|Պետք է կարդալ
uzum em sovorel|Ուզում եմ սովորել
ays xndiry bard e|Այս խնդիրը բարդ է
lucumy gtel em|Լուծումը գտել եմ
du chisht es|Դու ճիշտ ես
es sxalvel em|Ես սխալվել եմ
noric pordzenq|Նորից փորձենք
amen inch patrast e|Ամեն ինչ պատրաստ է
der patrast che|Դեռ պատրաստ չէ
lav mitq e|Լավ միտք է
indz dur e galis|Ինձ դուր է գալիս
es hamadzayn em|Ես համաձայն եմ
es hamadzayn chem|Ես համաձայն չեմ
mek rope spasir|Մեկ րոպե սպասիր
erku jam unem|Երկու ժամ ունեմ
hima jamanak chunem|Հիմա ժամանակ չունեմ
mi qich ush kgam|Մի քիչ ուշ կգամ
shut arden tun klinem|Շուտ արդեն տուն կլինեմ
chanaparhy erkar e|Ճանապարհը երկար է
avtobusy ushacel e|Ավտոբուսը ուշացել է
menq votqov enq gnum|Մենք ոտքով ենք գնում
ays vayry sirum em|Այս վայրը սիրում եմ
aystegh hangist e|Այստեղ հանգիստ է
ayntegh aghmuk ka|Այնտեղ աղմուկ կա
aysor andzrev e galis|Այսօր անձրև է գալիս
arevy durs e ekel|Արևը դուրս է եկել
qamin uzhgin e|Քամին ուժգին է
dzmerny tsurt e|Ձմեռը ցուրտ է
amary taq e|Ամառը տաք է
ashuny geghecik e|Աշունը գեղեցիկ է
garuny mot e|Գարունը մոտ է
ays nkary tesel es|Այս նկարը տեսել ես
nkary shat lavn e|Նկարը շատ լավն է
mi qani harc unem|Մի քանի հարց ունեմ
harcery uxarkel em|Հարցերը ուղարկել եմ
patasxany der chka|Պատասխանը դեռ չկա
spasum em qez|Սպասում եմ քեզ
qez heto kgrenq|Քեզ հետո կգրենք
ari sksenq ashxatanqy|Արի սկսենք աշխատանքը
mer npataky parz e|Մեր նպատակը պարզ է
amen qayly grancir|Ամեն քայլը գրանցիր
stugir ays toxery|Ստուգիր այս տողերը
ays bary jnjir|Այս բառը ջնջիր
nor tox avelacru|Նոր տող ավելացրու
texty pahel em|Տեքստը պահել եմ
fayly bacvel e|Ֆայլը բացվել է
papkan gtel em|Պապկան գտել եմ
hamakargichy miacrats e|Համակարգիչը միացրած է
kapy verakangnvel e|Կապը վերականգնվել է
ays masy poxel petq e|Այս մասը փոխել պետք է
verjin qayly mnacel e|Վերջին քայլը մնացել է
avartenq u hangstananq|Ավարտենք ու հանգստանանք
"""

# Every ambiguity example has exactly one standalone `or`.
AMBIGUITY = """
lav or e|Լավ օր է
ays inch geghecik or e|Այս ինչ գեղեցիկ օր է
mek or kga|Մեկ օր կգա
erku or spasel em|Երկու օր սպասել եմ
erek or chi ekel|Երեք օր չի եկել
amen or kardum em|Ամեն օր կարդում եմ
amboghj or ashxatel em|Ամբողջ օր աշխատել եմ
mi or khandipenq|Մի օր կհանդիպենք
mek or aranc kap mnaci|Մեկ օր առանց կապ մնացի
ayspisi or erkar em spasel|Այսպիսի օր երկար եմ սպասել
aysor hangsti or e|Այսօր հանգստի օր է
vaghy azat or unem|Վաղը ազատ օր ունեմ
mi qani or petq e|Մի քանի օր պետք է
ays amis qani or ka|Այս ամիս քանի օր կա
shabatva vor or gas|Շաբաթվա որ օր գաս
aysinqn mek or mnac|Այսինքն մեկ օր մնաց
mi or araj em ekel|Մի օր առաջ եմ եկել
mi or heto kgam|Մի օր հետո կգամ
mek or el spasir|Մեկ օր էլ սպասիր
amen or qez em hishum|Ամեն օր քեզ եմ հիշում
amboghj or andzrev er|Ամբողջ օր անձրև էր
mi or miasin kgnanq|Մի օր միասին կգնանք
sa hishvelu or e|Սա հիշվելու օր է
aysor karevor or e|Այսօր կարևոր օր է
erku or azat em|Երկու օր ազատ եմ
gitem or galis es|Գիտեմ որ գալիս ես
asac or ush kga|Ասաց որ ուշ կգա
uzum em or mnas|Ուզում եմ որ մնաս
tesa or tun es|Տեսա որ տուն ես
lsel em or sovorum es|Լսել եմ որ սովորում ես
lav e or ekar|Լավ է որ եկար
vaxenum em or ushacel em|Վախենում եմ որ ուշացել եմ
grel em or spasum em|Գրել եմ որ սպասում եմ
karcum em or kstacvi|Կարծում եմ որ կստացվի
hamozvats em or chisht es|Համոզված եմ որ ճիշտ ես
du gites or qez em spasum|Դու գիտես որ քեզ եմ սպասում
menq tesanq or dury bac e|Մենք տեսանք որ դուռը բաց է
na haskacav or sxalvel e|Նա հասկացավ որ սխալվել է
shnorhakal em or ognecir|Շնորհակալ եմ որ օգնեցիր
urax em or aystegh es|Ուրախ եմ որ այստեղ ես
asa or patrast es|Ասա որ պատրաստ ես
gitem or bard e|Գիտեմ որ բարդ է
parz e or petq e stugel|Պարզ է որ պետք է ստուգել
lav kliner or skseinq|Լավ կլիներ որ սկսեինք
spasum em or veradarnas|Սպասում եմ որ վերադառնաս
chmoranas or vaghy das ka|Չմոռանաս որ վաղը դաս կա
na asac or fayly pahel e|Նա ասաց որ ֆայլը պահել է
nerir or ushacel em|Ներիր որ ուշացել եմ
hetakrkir e or sa ashxatum e|Հետաքրքիր է որ սա աշխատում է
petq e or noric pordzes|Պետք է որ նորից փորձես
"""

# Third column lists whitespace-separated source tokens that must be copied.
MIXED = """
aysor meeting ka|Այսօր meeting կա|meeting
es Python em sovorum|Ես Python եմ սովորում|Python
bacir GitHub|Բացիր GitHub|GitHub
mer server ashxatum e|Մեր server աշխատում է|server
nor model em pordzum|Նոր model եմ փորձում|model
ays dataset poqr e|Այս dataset փոքր է|dataset
petq e backup anel|Պետք է backup անել|backup
es online em|Ես online եմ|online
du offline es|Դու offline ես|offline
uxarkir link|Ուղարկիր link|link
es Zoom em bacel|Ես Zoom եմ բացել|Zoom
Google bacir|Google բացիր|Google
sa im laptop e|Սա իմ laptop է|laptop
es Windows em ogtagortsum|Ես Windows եմ օգտագործում|Windows
menq Linux unenq|Մենք Linux ունենք|Linux
bacir Visual Studio Code|Բացիր Visual Studio Code|Visual Studio Code
ays code stugir|Այս code ստուգիր|code
nor branch steghtsir|Նոր branch ստեղծիր|branch
petq e commit anel|Պետք է commit անել|commit
ays bug gtel em|Այս bug գտել եմ|bug
nor feature ka|Նոր feature կա|feature
petq e test grel|Պետք է test գրել|test
verjin update stacel em|Վերջին update ստացել եմ|update
ays version lav e|Այս version լավ է|version
bacir README.md|Բացիր README.md|README.md
uxarkir report.pdf|Ուղարկիր report.pdf|report.pdf
bacir https://github.com|Բացիր https://github.com|https://github.com
grel em test@example.com|Գրել եմ test@example.com|test@example.com
im username aram_dev e|Իմ username aram_dev է|username aram_dev
ays API arag e|Այս API արագ է|API
menq GPU unenq|Մենք GPU ունենք|GPU
Modal ashxatum e|Modal աշխատում է|Modal
Docker petq e|Docker պետք է|Docker
Whisper em pordzum|Whisper եմ փորձում|Whisper
ByT5 em yntrum|ByT5 եմ ընտրում|ByT5
es English em sovorum|Ես English եմ սովորում|English
ays button sexmir|Այս button սեղմիր|button
nor folder bacir|Նոր folder բացիր|folder
ays file pahel em|Այս file պահել եմ|file
na frontend e anum|Նա frontend է անում|frontend
es backend em grum|Ես backend եմ գրում|backend
ays request sxal e|Այս request սխալ է|request
petq e response stanal|Պետք է response ստանալ|response
im deadline vaghn e|Իմ deadline վաղն է|deadline
ays sprint avartvel e|Այս sprint ավարտվել է|sprint
es interview unem|Ես interview ունեմ|interview
du feedback unes|Դու feedback ունես|feedback
aysor training ka|Այսօր training կա|training
lav or e meeting anelu hamar|Լավ օր է meeting անելու համար|meeting
gitem or Python es sovorum|Գիտեմ որ Python ես սովորում|Python
"""

# Use unchanged English sentences to detect unwanted rewriting.
ENGLISH = """
yes or no
I am in the office
Can you help me
May I come in
We can meet today
Please open the file
Save this document
The server is online
I use Python
Open GitHub
Thank you
I am sorry
This is a test
See you tomorrow
Send me the link
My name is Anna
Turn on the light
It is time to go
Check the latest update
Do you have a minute
"""


# Parse and validate the frozen fixtures so all models are scored against the same annotated cases.
def build_cases():
    cases = []
    for category, block in (("ordinary", ORDINARY), ("ambiguity", AMBIGUITY),
                            ("mixed", MIXED), ("english", ENGLISH)):
        for number, line in enumerate(block.strip().splitlines(), 1):
            fields = line.split("|")
            source = fields[0]
            target = source if category == "english" else fields[1]
            source_tokens, target_tokens = source.split(), target.split()
            if len(source_tokens) != len(target_tokens):
                raise ValueError(f"Fixture requires aligned tokens: {line}")
            # Mark copied tokens so English preservation can be scored independently.
            if category == "english":
                protected = list(range(len(target_tokens)))
            elif category == "mixed":
                wanted = fields[2].split()
                protected = [i for i, token in enumerate(target_tokens) if token in wanted]
                if [target_tokens[i] for i in protected] != wanted:
                    raise ValueError(f"Missing or repeated preservation token: {line}")
            else:
                protected = []
            for i in protected:
                if source_tokens[i] != target_tokens[i]:
                    raise ValueError(f"Protected token changed: {line}")
            # Mark the one ambiguous token so context accuracy can be scored separately.
            focus = []
            if category == "ambiguity":
                indices = [i for i, token in enumerate(source_tokens) if token == "or"]
                if len(indices) != 1 or target_tokens[indices[0]] not in {"օր", "որ"}:
                    raise ValueError(f"Bad ambiguity annotation: {line}")
                focus = indices
            cases.append({
                "id": f"{category}-{number:03d}", "input": source, "target": target,
                "category": category, "protected_token_indices": protected,
                "focus_token_indices": focus, "source": "assistant-authored",
                "review_status": "draft-awaiting-native-human-review",
                "split": "diagnostic-only-do-not-train", "version": VERSION,
            })
    # Verify counts and label balance before computing benchmark metrics.
    if dict(Counter(c["category"] for c in cases)) != EXPECTED_COUNTS:
        raise ValueError("Unexpected category counts")
    if len({c['input'].casefold() for c in cases}) != len(cases):
        raise ValueError("Duplicate input")
    choices = Counter(c["target"].split()[c["focus_token_indices"][0]]
                      for c in cases if c["category"] == "ambiguity")
    if choices != {"օր": 25, "որ": 25}:
        raise ValueError("Ambiguity set is not balanced")
    return cases


# Serialize the cases deterministically so the dataset content has a stable checksum.
def canonical_jsonl(cases):
    return "".join(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n" for c in cases)


# Describe the fixture counts, provenance and checksum so diagnostic results can be reproduced.
def manifest(cases):
    payload = canonical_jsonl(cases)
    return {
        "version": VERSION, "count": len(cases),
        "categories": dict(Counter(c["category"] for c in cases)),
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "authorship": "Assistant-authored examples, not a collected natural-message corpus",
        "review": "Structural checks passed; independent native human review pending",
        "normalization": "Exact text and Unicode code points; case and spaces count in CER",
        "usage": "Diagnostic only; never train on these cases or report as independent final test",
        "reference_policy": "Single draft reference per input; alternatives need human adjudication",
    }

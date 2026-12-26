# ArmType

**An Armenian writing assistant for Latin-script Armenian and spoken Armenian.**

ArmType turns informal Latin-script Armenian into editable Armenian text.
It uses sentence context to distinguish forms such as **օր** and **որ** and
tries to preserve English words and identifiers in mixed-language messages.
The editor also offers spelling suggestions, saved personal corrections, and
optional Armenian dictation.

![ArmType title card showing an Armenian transliteration example](docs/images/armtype-cover.png)

| Example input | Target output |
| --- | --- |
| `lav or e` | Լավ օր է |
| `gitem or galis es` | Գիտեմ որ գալիս ես |

## See the editor

![ArmType editor with Latin-script Armenian on the left and the converted Armenian text on the right](docs/images/editor.png)

The editor preserves the English identifier in this mixed-language example.

![ArmType spelling suggestion with one-time and saved correction options](docs/images/correction.png)

Apply a spelling suggestion once or remember it in your account. Dictation
records audio in the browser and returns the transcript to the same editor.
The screenshots use synthetic examples from the working prototype.

## How I built it

~~~mermaid
flowchart LR
    A[Browser editor] --> B[FastAPI]
    B --> C[Fine-tuned ByT5-small]
    C --> E[Text rules and spelling suggestions]
    E --> A
    B --> D[FastConformer INT8 dictation]
    D --> A
    B <--> F[SQLite accounts and saved corrections]
~~~

The [rule-based baseline](armtype/transliteration/rules.py) maps Latin letters
and letter pairs. The [data pipeline](armtype/data/prepare_final.py) generates
alternative Latin-script inputs from Armenian targets and keeps variants of
each source together when splitting the data. The
[fine-tuning code](armtype/training/pilot.py) adapts Google's byte-level
ByT5-small to sentence-level transliteration. FastAPI connects the
[browser editor](armtype/ui/) to the [Modal runtime](infra/modal_app.py),
which also supports Armenian FastConformer INT8 dictation. SQLite stores
accounts and saved corrections.

## Evaluation

These character error rates (CER) were measured on the same **705 held-out
examples**. Lower is better.

| System | CER |
| --- | ---: |
| Rule-based baseline | 12.93% |
| Fine-tuned ByT5-small, raw output | 1.10% |
| Evaluated editor with post-processing | 1.0658% |

On a separate set of 200 diagnostic examples, the evaluated editor preserved
**52 of 53** labeled English positions. Names, unfamiliar spellings, and mixed
Armenian–Russian system labels can still require human review. These results
describe the evaluated checkpoint and test sets. See the
[evaluation code](armtype/evaluation/) and [training notes](docs/TRAINING.md).

## Quick start

The baseline demo runs with Python 3.11+ and the standard library.

~~~sh
git clone https://github.com/ssargsyann/armtype.git
cd armtype
python -m armtype --check
python -c "from armtype.transliteration.rules import transliterate; print(transliterate('lav or e'))"
~~~

The baseline prints **Լավ որ է**. The first row of the example table shows
the intended contextual result.

### Run the full editor

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), set up
   the Modal CLI, and authenticate in your own workspace.

   ~~~sh
   uv tool install modal==1.6.4
   modal setup
   ~~~

2. Copy [.env.example](.env.example) to `.env`. Set
   `ARMTYPE_MODAL_APP`, `ARMTYPE_MODAL_VOLUME`,
   and `MODAL_PROFILE` for your workspace. Set
   `ARMTYPE_EPHEMERAL_DB=1` for a preview with disposable accounts.
3. Provide a compatible checkpoint with the weights, tokenizer and ArmType
   configuration, plus a `latest.json` pointer. The fine-tuned
   checkpoint and evaluation data are stored privately. Contact the maintainer
   to request access. The [Modal setup guide](docs/MODAL.md) specifies the
   Volume layout.
4. Start the preview and open the URL printed by Modal.

   ~~~sh
   uv run --no-project --env-file .env modal serve infra/modal_app.py::app
   ~~~

   FastConformer is the default speech backend. The browser needs HTTPS and
   microphone permission for dictation. See the [data notes](docs/DATA.md) for
   provenance and [training notes](docs/TRAINING.md) for experiments.

## Repository map

| Path | What it contains |
| --- | --- |
| [armtype/data/](armtype/data/) | Data preparation and transliteration variants |
| [armtype/training/](armtype/training/) | ByT5 fine-tuning and checkpoint management |
| [armtype/evaluation/](armtype/evaluation/) | Metrics and diagnostic checks |
| [armtype/transliteration/](armtype/transliteration/) | Baseline, text rules, and spelling suggestions |
| [armtype/ui/](armtype/ui/) and [infra/](infra/) | Browser editor, FastAPI, and Modal deployment |
| [armtype/dictation/](armtype/dictation/) | Armenian speech-recognition adapters |

## License and credits

ArmType's original source is released under the [MIT License](LICENSE).
Models, datasets, and libraries retain their respective terms. Attribution and
license links are collected in [Third-party notices](docs/THIRD_PARTY_NOTICES.md).

Built by [Sargis](https://github.com/ssargsyann) as an Armenian Code Academy project.

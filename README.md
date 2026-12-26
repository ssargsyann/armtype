# ArmType

ArmType is my Armenian writing assistant. It turns Armenian typed in Latin
letters into editable Armenian text. The prototype also supports Armenian
dictation, spelling suggestions, and saved corrections.

| Latin-script Armenian | Armenian |
|---|---|
| lav or e | Լավ օր է |
| gitem or galis es | Գիտեմ որ գալիս ես |

## What I built

I began with fixed transliteration rules and fine-tuned ByT5-small so that
surrounding words could help disambiguate forms such as **օր** and **որ**.
The prototype combines a FastAPI editor, SQLite for saved corrections, and
FastConformer for Armenian dictation.

## Evaluation

On the same 705 held-out examples, the rule-based baseline reached **12.93%
character error rate**, the fine-tuned ByT5 reached **1.10%** before web
post-processing, and the evaluated web version reached **1.0658%**. These
figures describe that evaluation set. Names and system terms in mixed-language
messages can still require review.

## Access

This is the public portfolio for ArmType. For a walkthrough, integration
discussion, or access to use the project, contact me via my GitHub profile
or open an issue here. You can link to this overview when sharing the project.

Built by [Sargis](https://github.com/ssargsyann).

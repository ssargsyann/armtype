"""Authored auxiliary examples, grouped by template before any romanization.

These are synthetic supplements, not evidence of natural code-switching quality.
Templates in validation and test are absent from training. Slot vocabulary is
shared deliberately so validation tests new sentence contexts with known words.
"""

import re

# Include names and identifiers that should retain their original Latin spelling.
TERMS = (
    'Python', 'GitHub', 'Docker', 'Modal', 'Whisper', 'ByT5', 'Linux', 'Windows',
    'TensorFlow', 'PyTorch', 'FastAPI', 'NumPy', 'JavaScript', 'TypeScript',
    'Visual Studio Code', 'Google Colab', 'Hugging Face', 'Jupyter Notebook',
    'API', 'GPU', 'CPU', 'JSON', 'CSV', 'README.md', 'config.json', 'main.py',
    'user_name', 'model_id', 'https://example.org', 'team@example.org',
    'machine learning', 'deep learning',
)

# Group mixed-language sentences by split to test language preservation on distinct templates.
MIXED_TEMPLATES = {
    'train': (
        'Այս հանդիպմանը միասին քննարկելու ենք {term}',
        'Իմ հաջորդ հաղորդագրության մեջ նշելու եմ {term}',
        'Խնդրում եմ այստեղ անփոփոխ թողնել {term}',
        'Այս բաժնում օրինակների համար օգտագործում ենք {term}',
        'Աշխատանքն ավարտելուց առաջ պետք է ստուգել {term}',
        'Վերջին հաշվետվության մեջ արդեն ավելացրել եմ {term}',
        'Մեր դասընթացի նյութերում հաճախ հանդիպում է {term}',
        'Հարցի պատասխանը գտնելու համար որոնիր {term}',
        'Նոր փաստաթղթում առանձին նկարագրելու եմ {term}',
        'Այս աղյուսակի առաջին տողում գրված է {term}',
    ),
    'validation': (
        'Այս քննարկման ավարտին նորից կանդրադառնանք {term}',
        'Ուսուցիչը խնդրեց հաջորդ էջում գրել {term}',
        'Պահպանված գրառման մեջ անմիջապես նկատեցի {term}',
    ),
    'test': (
        'Վաղվա շնորհանդեսի համար պատրաստած նյութում կա {term}',
        'Իմ ուղարկած նամակի երկրորդ պարբերությունում նշված է {term}',
        'Ընկերս առաջարկեց մանրամասն ուսումնասիրել {term}',
    ),
}

# Include all-English controls to teach the model to copy already-English input.
ENGLISH_TEMPLATES = {
    'train': (
        'Please review the notes about {term} before lunch',
        'We will discuss {term} during the next session',
        'I can find more information about {term} later',
        'May we include {term} in the presentation',
        'There is an example of {term} on the next page',
        'Choose this option or read the guide about {term}',
    ),
    'validation': (
        'Could you explain how {term} fits into this plan',
        'Our meeting in May will cover {term}',
    ),
    'test': (
        'My colleague wrote a detailed note about {term}',
        'You can ask me another question about {term} tomorrow',
    ),
}


# Expand split-specific templates so training examples cover English preservation without sharing templates across splits.
def auxiliary_anchors():
    for category, templates_by_split, terms in (
        ('synthetic-mixed', MIXED_TEMPLATES, TERMS),
        ('synthetic-english', ENGLISH_TEMPLATES, TERMS[:16]),
    ):
        for split, templates in templates_by_split.items():
            for i, template in enumerate(templates):
                group = f'{category}:{split}:template-{i:02d}'
                for j, term in enumerate(terms):
                    yield {'target': template.format(term=term), 'split': split,
                           'group_id': group, 'source_id': f'{group}:slot-{j:02d}',
                           'source': 'ArmType assistant-authored templates',
                           'category': category, 'license': 'CC BY-SA 4.0',
                           'review_status': 'synthetic-awaiting-human-review'}


# Use lowercase everyday terms, branded terms and identifiers with digits and underscores.
MIXED_V4_TERMS = {
    "it": (
        "server", "dataset", "config", "API", "README", "GitHub", "Python", "Docker",
        "pull request", "feature flag", "release", "branch", "backend", "frontend",
        "cache", "log file", "source map", "bug report", "build", "unit test",
    ),
    "office": (
        "meeting", "deadline", "agenda", "spreadsheet", "invoice", "budget", "report",
        "contract", "calendar", "dashboard", "feedback", "presentation", "ticket",
        "planning", "checklist", "status update", "slides", "shared drive", "follow-up", "draft",
    ),
    "identifier": (
        "user_dev", "v2", "team_42", "QA_07", "build_08", "report_v3", "task_419",
        "login_v2", "run_2026", "api_v3", "cache_v10", "readme_2.md", "branch_404",
        "ops_01", "caseID_10", "q4_budget", "dev_2026", "prod_v5", "flag_2", "srv_12",
    ),
}

# Assign whole template families to a split before expanding them into sentences.
MIXED_V4_TEMPLATES = {
    'train': (
        'Բացիր {term}-ը ու մի քիչ սպասիր',
        'Գտա {term}-ը երեկվա գրառումների մեջ',
        'Վաղը ժամանակ կունենա՞ս նայելու {term}-ին',
        'Իմ նամակի վերնագրում նշված է {term}',
        'Հանդիպումից հետո միասին կքննարկենք {term}-ը',
        'Ինձ հուշեցին սկզբում ստուգել {term}-ը',
        'Նոր աշխատակիցը դեռ չի ճանաչում {term}-ը',
        'Արի առանց շտապելու մի անգամ էլ անցնենք {term}-ով',
        'Թիմին ասացի՝ այսօր առաջնահերթ է {term}-ը',
        'Մի փակիր էջը մինչև չգտնես {term}-ը',
        'Առավոտյան գրասեղանիս մոտ խոսեցինք {term}-ի մասին',
        'Մեզ հարցրին՝ որտեղ կարելի է գտնել {term}-ը',
        'Ավարտելուց առաջ ստուգիր որ ճիշտ ես գրել {term}',
        'Երեկ երեկոյան նշում արեցի {term}-ի կողքին',
        'Լավ կլինի այս անգամ սկսել {term}-ից',
        'Տեղափոխությունից հետո կրկին հասանելի դարձավ {term}-ը',
        'Այս հարցի վերաբերյալ իմ միակ նշումը {term} է',
        'Քեզ հարմար պահին մեկնաբանություն գրիր {term}-ի վերաբերյալ',
        'Այսօր ո՞վ է պատասխանելու {term}-ի մասին հարցերին',
        'Ճաշից առաջ հիշեցրու ինձ վերադառնալ {term}-ին',
    ),
    'validation': (
        'Հերթափոխի մատյանում առանձին տողով պահել են {term}',
        'Կես ժամ է փորձում եմ {term}-ն առանձնացնել մնացածից',
    ),
    'test': (
        'Շաբաթվա վերջի ցուցակում նորից հայտնվեց {term}',
        'Քննարկման ընթացքում ձեռք չտվեցինք {term}-ին քանի որ արդեն ստուգված էր',
    ),
}

# Emit 1,440 anchors with traceable families and explicit term categories.
def mixed_v4_anchors():
    # Reject duplicate template text across all splits before expansion.
    all_templates = [value for templates in MIXED_V4_TEMPLATES.values() for value in templates]
    if len(all_templates) != len(set(all_templates)):
        raise ValueError('A mixed template was assigned more than once')
    for split, templates in MIXED_V4_TEMPLATES.items():
        for template_index, template in enumerate(templates):
            group = f'mixed-v4:{split}:template-{template_index:02d}'
            for term_kind, terms in MIXED_V4_TERMS.items():
                for term_index, term in enumerate(terms):
                    yield {
                        'target': template.format(term=term), 'split': split,
                        'group_id': group, 'source_id': f'{group}:{term_kind}-{term_index:02d}',
                        'source': 'ArmType assistant-authored mixed-v4 templates',
                        'category': 'synthetic-mixed', 'license': 'CC BY-SA 4.0',
                        'review_status': 'synthetic-awaiting-human-review', 'term_kind': term_kind,
                        'has_armenian_suffix': bool(re.search(r'\{term\}-[Ա-Ֆա-ֆև]', template)),
                    }

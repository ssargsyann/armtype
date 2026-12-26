"""Exact metrics and token edit alignment, using only Python's standard library."""


# Align reference and output with edit distance so insertions and deletions do not shift token annotations.
def alignment(reference, hypothesis):
    """Return edit distance and reference-index to hypothesis-index mapping.

    Substitution/deletion/insertion each cost one. Ties prefer diagonal, then
    deletion. Insertions and deletions therefore do not shift annotation indices.
    """
    # Fill the edit-distance matrix so the reference and hypothesis can be aligned consistently.
    n, m = len(reference), len(hypothesis)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i-1][j-1] + (reference[i-1] != hypothesis[j-1]),
                           dp[i-1][j] + 1, dp[i][j-1] + 1)
    # Trace the chosen edits back so annotated words can be matched to output positions.
    mapping, i, j = {}, n, m
    while i or j:
        if i and j and dp[i][j] == dp[i-1][j-1] + (reference[i-1] != hypothesis[j-1]):
            mapping[i-1] = j-1
            i, j = i-1, j-1
        elif i and dp[i][j] == dp[i-1][j] + 1:
            mapping[i-1] = None
            i -= 1
        else:
            j -= 1
    return dp[n][m], mapping


# Accumulate character, sentence and annotated token scores for a group of cases.
def _score(cases, predictions):
    edits = chars = exact = protected = kept = focus = correct = eng = eng_exact = 0
    for case in cases:
        output = predictions[case["id"]]
        ref = case["target"]
        edits += alignment(ref, output)[0]
        chars += len(ref)
        exact += output == ref
        # Align words separately from characters so omissions do not shift protected token indices.
        rt, ht = ref.split(), output.split()
        _, mapping = alignment(rt, ht)
        for key in ("protected_token_indices", "focus_token_indices"):
            for i in case[key]:
                j = mapping[i]
                equal = j is not None and rt[i] == ht[j]
                if key == "protected_token_indices":
                    protected += 1
                    kept += equal
                else:
                    focus += 1
                    correct += equal
        # Track verbatim all-English output because preserving some words is insufficient.
        if case["category"] == "english":
            eng += 1
            eng_exact += output == case["input"]
    # Return None when no examples contribute to a metric.
    def ratio(a, b):
        return a / b if b else None
    return {
        "examples": len(cases), "sentence_exact": ratio(exact, len(cases)),
        "cer": ratio(edits, chars), "character_edits": edits, "reference_characters": chars,
        "protected_tokens": protected, "protected_tokens_exact": ratio(kept, protected),
        "ambiguity_tokens": focus, "ambiguity_accuracy": ratio(correct, focus),
        "english_sentences": eng, "english_unchanged": ratio(eng_exact, eng),
    }


# Require a complete set of text predictions so overall and category metrics are comparable.
def evaluate(cases, predictions):
    if set(predictions) != {c["id"] for c in cases}:
        raise ValueError("Missing or extra prediction IDs")
    if not all(isinstance(v, str) for v in predictions.values()):
        raise ValueError("Predictions must be text")
    return {"overall": _score(cases, predictions), "by_category": {
        category: _score([c for c in cases if c["category"] == category], predictions)
        for category in sorted({c["category"] for c in cases})
    }}

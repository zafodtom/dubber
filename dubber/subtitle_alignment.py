"""Order-preserving Czech draft alignment to VTT speech units.

Czech subtitle timestamps are never used. Sentence punctuation guides text
boundaries where available; this is not semantic alignment and requires review.
"""
from __future__ import annotations

from copy import deepcopy
import re

_END = re.compile(r"[.!?…][\"'’”»„)\]]*$")
_CLAUSE = re.compile(r"[,;:][\"'’”»„)\]]*$")


def apply_czech_translation(czech_cues, timed_segments):
    """Allocate every Czech word exactly once, preferring sentence boundaries."""
    if not czech_cues or not timed_segments:
        raise ValueError("Chybí český překlad nebo časované repliky VTT.")
    words = " ".join(c.text.strip() for c in czech_cues if c.text.strip()).split()
    n = len(timed_segments)
    if len(words) < n:
        raise ValueError(
            "České titulky obsahují méně slov než počet VTT replik. "
            "Automatické rozdělení by vynechalo některé repliky; upravte podklady."
        )
    result = deepcopy(timed_segments)
    weights = [max(1, len(s.source_text.split())) for s in timed_segments]
    total = sum(weights)
    # Exact sentence counts are useful only when every source unit is
    # a finished single sentence and the Czech punctuation agrees.
    endings = [i+1 for i, word in enumerate(words) if _END.search(word)]
    if (len(endings) == n and endings[-1] == len(words)
            and all(_END.search(s.source_text.rstrip())
                    and sum(bool(_END.search(w)) for w in s.source_text.split()) == 1
                    for s in timed_segments)):
        cuts = endings
    else:
        cuts = []
        pos = 0
        accumulated = 0
        for i, (segment, weight) in enumerate(zip(timed_segments, weights)):
            accumulated += weight
            if i == n-1:
                cuts.append(len(words))
                break
            lo, hi = pos+1, len(words)-(n-i-1)
            ideal = max(lo, min(hi, round(len(words)*accumulated/total)))
            radius = min(6, max(2, round(weight*0.5)))
            terminal = bool(_END.search(segment.source_text.rstrip()))
            def score(cut):
                word = words[cut-1]
                # Prefer punctuation only near the expected source boundary,
                # so no individual break can shift the whole remaining draft.
                bonus = (3.0 if _END.search(word) else
                         1.0 if _CLAUSE.search(word) else 0.0) if terminal else (
                         1.0 if _CLAUSE.search(word) else 0.0)
                return (abs(cut-ideal)-bonus, abs(cut-ideal), cut)
            pos = min(range(max(lo, ideal-radius), min(hi, ideal+radius)+1), key=score)
            cuts.append(pos)
    pos = 0
    for segment, cut in zip(result, cuts):
        text = " ".join(words[pos:cut])
        segment.draft_czech = text
        segment.czech_text = text
        segment.locked_text = False
        pos = cut
    assert pos == len(words)
    return result

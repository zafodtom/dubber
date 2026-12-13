"""Order-preserving Czech text alignment to authoritative Descript VTT segments.

The Czech SRT is a translation source only: its timestamps are never used.
For differently segmented subtitle files, this is a conservative deterministic
first draft for human review, not a semantic/linguistic alignment guarantee.
"""
from __future__ import annotations

from copy import deepcopy


def apply_czech_translation(czech_cues, timed_segments):
    """Allocate *all* Czech words once, following VTT segment order and lengths.

    VTT's ID, start/end, original text and speaker are never changed. Czech
    cue timestamps are completely ignored. Require user review before export.
    """
    if not czech_cues or not timed_segments:
        raise ValueError("Chybí český překlad nebo časované repliky VTT.")
    words = " ".join(c.text.strip() for c in czech_cues if c.text.strip()).split()
    if len(words) < len(timed_segments):
        raise ValueError(
            "České titulky obsahují méně slov než počet VTT replik. "
            "Automatické rozdělení by vynechalo některé repliky; upravte podklady."
        )
    # When segmentation is already identical, reuse every Czech cue intact.
    # This avoids unnecessarily slicing natural sentences into random words.
    if len(czech_cues) == len(timed_segments):
        result = deepcopy(timed_segments)
        for seg, cue in zip(result, czech_cues):
            seg.draft_czech = cue.text.strip()
            seg.czech_text = cue.text.strip()
            seg.locked_text = False
        return result

    # Word-count rather than time-based weights: the SRT timing is not trusted.
    weights = [max(1, len(s.source_text.split())) for s in timed_segments]
    result = deepcopy(timed_segments)
    # Reserve one Czech word per target to guarantee nonempty draft texts.
    remaining = len(words) - len(result)
    total = sum(weights)
    quotas = [remaining * w / total for w in weights]
    extra = [int(q) for q in quotas]
    outstanding = remaining - sum(extra)
    order = sorted(range(len(extra)), key=lambda i: (-(quotas[i] - extra[i]), i))
    for idx in order[:outstanding]:
        extra[idx] += 1
    pos = 0
    for segment, amount in zip(result, extra):
        take = 1 + amount
        text = " ".join(words[pos:pos + take])
        segment.draft_czech = text
        segment.czech_text = text
        segment.locked_text = False
        pos += take
    assert pos == len(words)
    return result

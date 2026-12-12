"""Conservative project-name matching for saved dubbing voice profiles.

Only unambiguous whole-token profile names are chosen. Never guess from a
substring inside another word or silently override a saved project choice.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path


def _tokens(value: str) -> tuple[str, ...]:
    value = unicodedata.normalize("NFKC", value).casefold()
    # Ignore ordinary punctuation/separators in filenames and profile names,
    # but preserve non-Latin letters, including accented Czech names.
    return tuple(re.findall(r"[^\W_]+", value, flags=re.UNICODE))


def match_project_voice(project_name: str | Path, profile_names) -> str | None:
    """Choose one longest matching profile; ambiguous ties have no auto-selection."""
    project = _tokens(Path(project_name).name)
    if not project:
        return None
    candidates = []
    for name in profile_names:
        words = _tokens(str(name))
        if not words or len(words) > len(project):
            continue
        if any(project[i:i+len(words)] == words
               for i in range(len(project) - len(words) + 1)):
            candidates.append((len(words), len("".join(words)), str(name)))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    best = candidates[0][:2]
    tied = [name for n, length, name in candidates if (n, length) == best]
    return tied[0] if len(tied) == 1 else None

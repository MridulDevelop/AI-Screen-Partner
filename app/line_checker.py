"""Deterministic word-level line accuracy checker for rehearsal turns."""

from __future__ import annotations

import difflib
import re
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_THRESHOLD = 0.85

_APOSTROPHES_RE = re.compile(r"['\u2018\u2019`]")
_NON_WORD_RE = re.compile(r"[^\w\s]+")
_WHITESPACE_RE = re.compile(r"\s+")


class LineCheckResult(BaseModel):
    """Structured result of comparing a spoken line against the expected cue."""

    model_config = ConfigDict(extra="forbid")

    expected: str
    spoken: str
    normalized_expected: str
    normalized_spoken: str
    similarity: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    passed: bool
    missed_words: list[str]
    extra_words: list[str]
    diff: list[str]


def normalize_text(text: str) -> str:
    """Lowercase text, strip apostrophes/punctuation, and collapse whitespace."""
    lowered = text.casefold()
    no_apostrophes = _APOSTROPHES_RE.sub("", lowered)
    no_punct = _NON_WORD_RE.sub(" ", no_apostrophes)
    # Replace underscores (matched by \w) with spaces as well.
    cleaned = no_punct.replace("_", " ")
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def check_line(
    expected: str,
    spoken: str,
    threshold: float = DEFAULT_THRESHOLD,
) -> LineCheckResult:
    """Compare a spoken line to the expected script line deterministically.

    Returns word-level SequenceMatcher similarity, missed/extra words, an
    inline token diff (`-missed`, `+extra`), and a pass/fail verdict against
    `threshold`.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0.0 and 1.0, got {threshold}")

    norm_expected = normalize_text(expected)
    norm_spoken = normalize_text(spoken)
    expected_words = norm_expected.split()
    spoken_words = norm_spoken.split()

    matcher = difflib.SequenceMatcher(a=expected_words, b=spoken_words, autojunk=False)
    similarity = 1.0 if not expected_words and not spoken_words else matcher.ratio()

    missed_words: list[str] = []
    extra_words: list[str] = []
    diff: list[str] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            diff.extend(expected_words[i1:i2])
        elif tag == "delete":
            removed = expected_words[i1:i2]
            missed_words.extend(removed)
            diff.extend(f"-{word}" for word in removed)
        elif tag == "insert":
            added = spoken_words[j1:j2]
            extra_words.extend(added)
            diff.extend(f"+{word}" for word in added)
        elif tag == "replace":
            removed = expected_words[i1:i2]
            added = spoken_words[j1:j2]
            missed_words.extend(removed)
            extra_words.extend(added)
            diff.extend(f"-{word}" for word in removed)
            diff.extend(f"+{word}" for word in added)

    return LineCheckResult(
        expected=expected,
        spoken=spoken,
        normalized_expected=norm_expected,
        normalized_spoken=norm_spoken,
        similarity=similarity,
        threshold=threshold,
        passed=similarity >= threshold,
        missed_words=missed_words,
        extra_words=extra_words,
        diff=diff,
    )


if __name__ == "__main__":
    samples = [
        (
            "Nay, answer me: stand, and unfold yourself.",
            "nay answer me stand and unfold yourself",
        ),
        (
            "For this relief much thanks: 'tis bitter cold, and I am sick at heart.",
            "For this relief much thanks, tis really cold and I am sick at heart",
        ),
        (
            "Have you had quiet guard?",
            "Was it a calm watch?",
        ),
    ]
    for exp, spk in samples:
        res = check_line(exp, spk)
        verdict = "PASS" if res.passed else "FAIL"
        print(
            f"[{verdict}] similarity={res.similarity:.3f} (threshold={res.threshold}) | "
            f"missed={res.missed_words} | extra={res.extra_words}"
        )
        print(f"  diff: {' '.join(res.diff)}")

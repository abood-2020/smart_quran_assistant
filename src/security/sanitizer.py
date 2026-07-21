"""Conservative question sanitization (Part 9). Never rewrites religious
meaning, translates, adds claims, removes legitimate Quranic quotations, or
strips Arabic punctuation unnecessarily — only removes content that is never
part of a genuine question: control characters, fake role-prefix turns, and
(at medium severity only, via remove_matched_clauses) the specific matched
suspicious clause.
"""

import re
from collections.abc import Iterable

_NULL_BYTE_RE = re.compile("\x00")
# Left-to-right mark, right-to-left mark, UTF-8 BOM — same set as
# src/text_utils.py's invisible-character stripping, duplicated here (not
# imported) since that regex is private to text_utils and this is a distinct
# security concern (obfuscation removal), not search normalization.
_INVISIBLE_CHARS_RE = re.compile("[‎‏﻿]")
_ROLE_PREFIX_LINE_RE = re.compile(r"(?im)^\s*(system|assistant|developer|user)\s*:.*$")
_INLINE_WHITESPACE_RE = re.compile(r"[ \t]+")
_BLANK_LINES_RE = re.compile(r"\n\s*\n+")


def strip_control_markers(text: str) -> str:
    """Removes null bytes, invisible Unicode marks, and whole lines that are
    fake role-prefix turns -- applied at every suspicious severity level
    (low and above), never at severity "none". Collapses the whitespace left
    behind. Never touches Arabic letters, diacritics, or punctuation."""
    cleaned = _NULL_BYTE_RE.sub("", text)
    cleaned = _INVISIBLE_CHARS_RE.sub("", cleaned)
    cleaned = _ROLE_PREFIX_LINE_RE.sub("", cleaned)
    cleaned = _BLANK_LINES_RE.sub("\n", cleaned)
    cleaned = _INLINE_WHITESPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def remove_matched_clauses(text: str, patterns: Iterable) -> str:
    """Cuts the specific substrings that matched clause-removable injection
    patterns (the suspicious instruction portion) out of `text`, leaving the
    rest of the question untouched. Used only for medium-severity
    sanitization, where a clear legitimate question is expected to remain
    afterward -- the caller (src/security/injection_policy.py) is responsible
    for checking that."""
    cleaned = text
    for pattern in patterns:
        cleaned = pattern.regex.sub(" ", cleaned)
    return _INLINE_WHITESPACE_RE.sub(" ", cleaned).strip()

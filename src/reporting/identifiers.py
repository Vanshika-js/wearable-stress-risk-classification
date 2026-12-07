"""Sample identifiers entered by users: sanitising and a warning for values that look personal.

The application cannot make a user-entered identifier anonymous. It only limits length/characters and
warns when the text resembles an e-mail address, phone number or long ID number.
"""
from __future__ import annotations

import re

_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
_LONG_DIGITS = re.compile(r"\d[\d\s\-()+.]{6,}\d")
MAX_LEN = 64


def sanitize_identifier(text: str | None, max_len: int = MAX_LEN) -> str:
    """Strip control characters, collapse whitespace and cap the length; never returns an empty string."""
    t = _CONTROL.sub(" ", str(text or ""))
    t = re.sub(r"\s+", " ", t).strip()[:max_len]
    return t or "unnamed-sample"


def identifier_warning(text: str | None) -> str | None:
    """Return a warning if the identifier looks like personal data, else None."""
    t = str(text or "")
    if _EMAIL.search(t) or _LONG_DIGITS.search(t):
        return ("This identifier looks like an e-mail address, phone number or ID number. Use a neutral label "
                "(for example 'sample-01'): identifiers are stored in the local history and printed in the PDF as entered.")
    return None

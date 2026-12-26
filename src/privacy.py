"""Hide identifiers that the interface does not need to show.

The dataset is synthetic, but the app treats it as if it were real: names stay
visible because questions use them, dates of birth show only the year, and
medical record numbers show only their last three digits.
"""

import re

MASK = "•••"
NOT_STATED = "Not stated"

_DOB_LINE = re.compile(r"(DOB:\s*)(\d{4})-\d{2}-\d{2}")
_MRN_LINE = re.compile(r"(MRN:\s*)(\S+)")


def birth_year(dob: str | None) -> str:
    """Return "1978" for "1978-11-03"."""
    match = re.match(r"\s*(\d{4})", dob or "")
    return match.group(1) if match else NOT_STATED


def mask_mrn(mrn: str | None) -> str:
    """Return "•••485" for "MRN-1039485"."""
    digits = re.sub(r"\D", "", mrn or "")
    return f"{MASK}{digits[-3:]}" if len(digits) >= 3 else NOT_STATED


def mask_text(text: str) -> str:
    """Mask the DOB and MRN lines of a record's indexed text."""
    text = _DOB_LINE.sub(lambda m: f"{m.group(1)}{m.group(2)}-{MASK}", text)
    return _MRN_LINE.sub(lambda m: f"{m.group(1)}{mask_mrn(m.group(2))}", text)

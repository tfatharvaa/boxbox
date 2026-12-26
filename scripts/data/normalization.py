"""Explicit normalizers for source-derived categorical values."""

from __future__ import annotations

from typing import Any

import pandas as pd


MISSING_TEXT_TOKENS = {"", "<na>", "n/a", "na", "nan", "none", "null", "unknown"}


def normalize_text(value: Any, *, uppercase: bool = False) -> str | None:
    """Trim categorical text and treat serialized missing tokens as null.

    Apply only to categorical values and codes. Free-form race-control messages
    stay unchanged so the source wording remains auditable.
    """
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if text.casefold() in MISSING_TEXT_TOKENS:
        return None
    return text.upper() if uppercase else text


def normalize_compound(value: Any) -> str | None:
    """Return a trimmed uppercase compound, or None for missing sentinels."""
    return normalize_text(value, uppercase=True)


def normalize_status_code(value: Any) -> str | None:
    """Normalize a direct lap-status code without interpreting its meaning."""
    text = normalize_text(value)
    if text is None:
        return None
    try:
        numeric = float(text)
        if numeric.is_integer():
            return str(int(numeric))
    except ValueError:
        pass
    return text

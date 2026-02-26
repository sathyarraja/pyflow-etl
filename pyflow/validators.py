"""
validators.py — Q5, Q40
-------------------------
Q5:  Extract email domains and count frequency (list/dict comprehensions)
Q40: Validate email format, phone format, date ranges before loading
"""

import re
import logging
from datetime import date
from typing import Any
from collections import Counter

import pandas as pd

from pyflow.exceptions import ValidationError
from pyflow.utils import setup_logger

logger = setup_logger(__name__)

# ── Regex patterns (compiled once for performance) ────────────────────────────
_EMAIL_RE  = re.compile(r"^[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}$")
_PHONE_RE  = re.compile(r"^\+?1?\s?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}$")


# ─────────────────────────────────────────────────────────────────────────────
# Q5 — Email Domain Extractor using Comprehensions
# ─────────────────────────────────────────────────────────────────────────────
def extract_email_domains(emails: list[str]) -> dict[str, int]:
    """
    Q5: Use list/dict comprehensions to extract email domains and count frequency.

    Example:
        ["alice@gmail.com", "bob@yahoo.com", "carol@gmail.com"]
        → {"gmail.com": 2, "yahoo.com": 1}
    """
    # List comprehension: extract domain part from each valid email
    domains = [
        email.split("@")[1].lower()
        for email in emails
        if "@" in email and len(email.split("@")) == 2
    ]

    # Dict comprehension: count occurrences of each domain
    # (Counter is cleaner here but let's show the comprehension version too)
    domain_counts = {
        domain: domains.count(domain)
        for domain in set(domains)     # set() gives unique domains
    }

    # Sort by frequency descending
    sorted_counts = dict(sorted(domain_counts.items(), key=lambda x: -x[1]))
    logger.info(f"Extracted {len(sorted_counts)} unique email domains from {len(emails)} emails.")
    return sorted_counts


# ─────────────────────────────────────────────────────────────────────────────
# Q40 — Data Validation Before Loading
# ─────────────────────────────────────────────────────────────────────────────
def validate_email(email: Any) -> bool:
    """Return True if email matches standard format."""
    return bool(_EMAIL_RE.match(str(email))) if pd.notna(email) else False


def validate_phone(phone: Any) -> bool:
    """Return True if phone matches US format (flexible separators)."""
    return bool(_PHONE_RE.match(str(phone).strip())) if pd.notna(phone) else False


def validate_date_range(
    value: Any,
    min_date: date = date(2000, 1, 1),
    max_date: date | None = None,
) -> bool:
    """Return True if value is a date within [min_date, max_date]."""
    if max_date is None:
        max_date = date.today()
    try:
        d = pd.to_datetime(value).date()
        return min_date <= d <= max_date
    except Exception:
        return False


def validate_dataframe(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """
    Q40: Validate a DataFrame against a set of rules before loading.

    `rules` format:
        {
            "email":   "email",
            "phone":   "phone",
            "trip_date": "date_range",
            "fare_amount": {"type": "range", "min": 0, "max": 500}
        }

    Returns a DataFrame of INVALID rows for auditing.
    """
    invalid_mask = pd.Series(False, index=df.index)
    report = {}

    for col, rule in rules.items():
        if col not in df.columns:
            continue

        if rule == "email":
            bad = ~df[col].apply(validate_email)
        elif rule == "phone":
            bad = ~df[col].apply(validate_phone)
        elif rule == "date_range":
            bad = ~df[col].apply(validate_date_range)
        elif isinstance(rule, dict) and rule.get("type") == "range":
            bad = ~df[col].between(rule["min"], rule["max"])
        else:
            continue

        count = bad.sum()
        if count:
            report[col] = count
            invalid_mask |= bad

    if report:
        logger.warning(f"Validation failures: {report}")
    else:
        logger.info("All validation checks passed.")

    return df[invalid_mask]   # return invalid rows for inspection

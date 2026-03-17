"""Data validation for extracted lead information.

Validates phone numbers, emails, and URLs to catch LLM hallucinations
and ensure data quality before scoring and export.
"""

import re
from urllib.parse import urlparse

from .utils import logger


# Simple patterns — intentionally permissive to handle international formats
_EMAIL_RE = re.compile(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")
_PHONE_RE = re.compile(r"^[\d\s\-()+.]{7,20}$")
_JUNK_PHONES = {"555", "1234567", "0000000", "1111111", "123456"}


def validate_email(email: str | None) -> str | None:
    """Validate an email address. Returns cleaned email or None if invalid."""
    if not email:
        return None
    email = email.strip().lower()
    if not _EMAIL_RE.match(email):
        logger.debug(f"Invalid email filtered: {email}")
        return None
    # Filter obviously fake emails
    local = email.split("@")[0]
    if local in ("test", "example", "fake", "none", "null", "n/a", "na"):
        return None
    return email


def validate_phone(phone: str | None) -> str | None:
    """Validate a phone number. Returns cleaned phone or None if invalid."""
    if not phone:
        return None
    phone = phone.strip()
    if not _PHONE_RE.match(phone):
        logger.debug(f"Invalid phone filtered: {phone}")
        return None
    digits_only = re.sub(r"\D", "", phone)
    if len(digits_only) < 7:
        return None
    if digits_only in _JUNK_PHONES:
        return None
    return phone


def validate_url(url: str | None) -> str | None:
    """Validate a URL. Returns cleaned URL or None if invalid."""
    if not url:
        return None
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    parsed = urlparse(url)
    if not parsed.netloc or "." not in parsed.netloc:
        return None
    return url


def sanitize_lead_data(lead) -> None:
    """Validate and sanitize all contact data on a CompanyLead in-place.

    Replaces invalid emails/phones with None to prevent bad data
    from reaching the export or CRM.
    """
    lead.email = validate_email(lead.email)
    lead.phone = validate_phone(lead.phone)

    for dm in lead.decision_makers:
        dm.email = validate_email(dm.email)
        dm.phone = validate_phone(dm.phone)

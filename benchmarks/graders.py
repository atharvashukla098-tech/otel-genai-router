"""Deterministic graders for benchmarks/prompts.jsonl. No model is used to judge a model.

Each grader is a pure function ``(row, output_text) -> bool`` registered in ``GRADERS`` under the
``grader`` id used in prompts.jsonl. Expected answers live only in this module (constants, or
recomputed from the data in the prompt) and never in prompts.jsonl.

Output handling: surrounding whitespace and one Markdown code fence are removed; any other
extra prose makes the output wrong.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date, timedelta
from pathlib import Path

import jsonschema

PROMPTS_PATH = Path(__file__).with_name("prompts.jsonl")

_FENCE = re.compile(r"^```[A-Za-z]*\s*\n(.*?)\n?```$", re.DOTALL)
_NUMBER = re.compile(r"^\$?-?\d+(\.\d+)?$")
_INTEGER = re.compile(r"^\d+$")


def clean(text: str) -> str:
    """Strip whitespace and a single surrounding Markdown code fence."""
    text = (text or "").strip()
    match = _FENCE.match(text)
    return match.group(1).strip() if match else text


def load_prompts(path: Path = PROMPTS_PATH) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def prompts_sha256(path: Path = PROMPTS_PATH) -> str:
    """SHA-256 of the file with CRLF normalised to LF, so it is stable across checkouts."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def graders_sha256() -> str:
    """SHA-256 of benchmarks/graders.py with CRLF normalised to LF."""
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _parse_json(text: str):
    try:
        return json.loads(clean(text))
    except ValueError:
        return None


# --- expected answers -------------------------------------------------------------------------

EXPECTED_LABEL = {
    "cls-01": "billing",
    "cls-02": "negative",
    "cls-03": "high",
    "cls-04": "info",
    "cls-05": "request",
    "cls-06": "german",
    "cls-07": "no",
    "cls-08": "not-spam",
    "cls-09": "finance",
}

EXPECTED_FIELDS = {
    "ext-01": {
        "invoice_number": "INV-2041",
        "date": "2026-03-14",
        "total": 1250,
        "currency": "EUR",
    },
    "ext-02": {"title": "Team sync", "start_date": "2026-05-06", "duration_minutes": 75},
    "ext-03": {
        "street": "42 Calle Mayor",
        "city": "Madrid",
        "postal_code": "28013",
        "country": "Spain",
    },
    "ext-04": {
        "title": "Senior Data Engineer",
        "location": "Berlin, Germany",
        "salary_min": 70000,
        "salary_max": 90000,
    },
    "ext-05": {"name": "Lemon Pancakes", "servings": 4, "prep_minutes": 10},
    "ext-06": {"signed": "2026-03-03", "expires": "2027-11-09"},
    "ext-07": {"login_page": "done", "search": "in_progress", "export": "blocked"},
    "ext-08": {
        "emails": ["sales@example.com", "support@example.com"],
        "phones": ["+1 555 0100"],
    },
    "ext-09": {"name": "UltraLight Backpack 35L", "weight_kg": 0.85, "price": 129.99},
}

# Reasoning answers, each worked out by hand from the prompt text (see test_graders.py for the
# independent brute-force cross-checks).
RSN_SLOT = "E"  # not Monday, before 12:00, not Thursday, after 10:30 -> Wednesday 11:00
RSN_ORDER = ["r2", "r4", "r5", "r1", "r7", "r3", "r6"]
RSN_COUNT = 3  # orders 1, 5 and 9
RSN_AMOUNT = round(3 * 24.50 * 0.80 * 1.08 + 6.00, 2)  # 69.504 -> 69.50
RSN_FALSE_STATEMENT = 5  # an odd N makes statements 1, 4 and 6 false, so 5 is the false one
RSN_ASSIGNMENT = {"Ana": "design", "Ben": "test", "Cy": "code"}
RSN_DISTANCE = 12 * 30 * 0.80 * 1.609344  # 463.491072 km
RSN_INVENTORY = {"widgets": 105, "gadgets": 25, "total_units": 130}


def business_days(start: date, end: date, holidays: set[date]) -> int:
    days, day = 0, start
    while day <= end:
        if day.weekday() < 5 and day not in holidays:
            days += 1
        day += timedelta(days=1)
    return days


RSN_BUSINESS_DAYS = business_days(
    date(2026, 12, 24), date(2027, 1, 7), {date(2026, 12, 25), date(2027, 1, 1)}
)  # 9


# --- graders ----------------------------------------------------------------------------------


def exact_label(row: dict, text: str) -> bool:
    return (text or "").strip().lower() == EXPECTED_LABEL[row["id"]]


def json_fields(row: dict, text: str) -> bool:
    parsed = _parse_json(text)
    if not isinstance(parsed, dict):
        return False
    try:
        jsonschema.validate(parsed, row["schema"])
    except jsonschema.ValidationError:
        return False
    return parsed == EXPECTED_FIELDS[row["id"]]


def _integer(text: str, expected: int) -> bool:
    value = clean(text)
    return bool(_INTEGER.match(value)) and int(value) == expected


def _number(text: str, expected: float, tolerance: float) -> bool:
    value = clean(text)
    return bool(_NUMBER.match(value)) and abs(float(value.lstrip("$")) - expected) <= tolerance


def rsn_slot(row: dict, text: str) -> bool:
    return clean(text) == RSN_SLOT


def rsn_order(row: dict, text: str) -> bool:
    return _parse_json(text) == RSN_ORDER


def rsn_count(row: dict, text: str) -> bool:
    return _integer(text, RSN_COUNT)


def rsn_amount(row: dict, text: str) -> bool:
    return _number(text, RSN_AMOUNT, 0.01)


def rsn_false_statement(row: dict, text: str) -> bool:
    return _integer(text, RSN_FALSE_STATEMENT)


def rsn_assignment(row: dict, text: str) -> bool:
    return _parse_json(text) == RSN_ASSIGNMENT


def rsn_business_days(row: dict, text: str) -> bool:
    return _integer(text, RSN_BUSINESS_DAYS)


def rsn_distance(row: dict, text: str) -> bool:
    return _number(text, RSN_DISTANCE, 0.5)


def rsn_inventory(row: dict, text: str) -> bool:
    return _parse_json(text) == RSN_INVENTORY


GRADERS = {
    fn.__name__: fn
    for fn in (
        exact_label,
        json_fields,
        rsn_slot,
        rsn_order,
        rsn_count,
        rsn_amount,
        rsn_false_statement,
        rsn_assignment,
        rsn_business_days,
        rsn_distance,
        rsn_inventory,
    )
}


def grade(row: dict, text: str) -> bool:
    return GRADERS[row["grader"]](row, text)


def structural_validator(row: dict):
    """Router rule 4 check built only from the prompt row (labels or schema), never the key."""
    if row["task_type"] == "classification":
        labels = {label.lower() for label in row["labels"]}
        return lambda text: (text or "").strip().lower() in labels
    if row["task_type"] == "extraction":

        def valid(text: str) -> bool:
            parsed = _parse_json(text)
            if parsed is None:
                return False
            try:
                jsonschema.validate(parsed, row["schema"])
            except jsonschema.ValidationError:
                return False
            return True

        return valid
    return None

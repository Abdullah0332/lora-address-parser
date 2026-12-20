"""Prompt construction and output parsing for the language model."""

from __future__ import annotations

import json

from .schema import FIELDS, Fields, empty_fields

SYSTEM_PROMPT = (
    "You extract postal address fields. Reply with one JSON object with exactly these keys: "
    + ", ".join(FIELDS)
    + ". Use null for a field that is not in the address. Copy values as written, but write "
    "street types in full (Str. becomes Straße, St becomes Street), write the country as an "
    "ISO 3166-1 alpha-2 code and a US state as its two-letter code. Only fill in the country "
    "if the address states it."
)


def build_messages(address_text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": address_text.strip()},
    ]


def format_target(fields: Fields) -> str:
    """The exact string the model is trained to produce for a record."""
    ordered = {name: fields.get(name) for name in FIELDS}
    return json.dumps(ordered, ensure_ascii=False)


def parse_model_output(output: str) -> tuple[Fields, bool]:
    """Read the first JSON object in the output; returns the fields and whether one was found."""
    fields = empty_fields()
    start = output.find("{")
    if start == -1:
        return fields, False
    try:
        parsed, _ = json.JSONDecoder().raw_decode(output[start:])
    except json.JSONDecodeError:
        return fields, False
    if not isinstance(parsed, dict):
        return fields, False
    for name in FIELDS:
        value = parsed.get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = str(value)  # models sometimes emit 12 for a house number
        fields[name] = value if isinstance(value, str) and value.strip() else None
    return fields, True

"""The output schema shared by the generator, the baseline, the LLM prompt and the metrics."""

from __future__ import annotations

import re

# Order matters: it is the key order of the JSON the model is trained to emit.
FIELDS: tuple[str, ...] = (
    "street",
    "house_number",
    "unit",
    "postal_code",
    "city",
    "state",
    "country",
)

Fields = dict[str, str | None]

_WHITESPACE = re.compile(r"\s+")


def empty_fields() -> Fields:
    return {name: None for name in FIELDS}


def normalize_value(value: object) -> str | None:
    """Comparison form: case-folded ("ß" equals "ss"), whitespace collapsed, empty is None."""
    if not isinstance(value, str):
        return None
    cleaned = _WHITESPACE.sub(" ", value).strip().casefold()
    return cleaned or None


US_STATES: dict[str, str] = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas",
    "CA": "California", "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware",
    "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho",
    "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
    "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
    "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi",
    "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
    "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina",
    "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah",
    "VT": "Vermont", "VA": "Virginia", "WA": "Washington", "WV": "West Virginia",
    "WI": "Wisconsin", "WY": "Wyoming",
}

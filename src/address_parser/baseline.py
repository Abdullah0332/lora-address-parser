"""Rule-based address parser used as the baseline. It knows formats, not city or street names."""

from __future__ import annotations

import json
import re
import sys

from .schema import US_STATES, Fields, empty_fields

COUNTRY_ALIASES: dict[str, str] = {
    "germany": "DE", "deutschland": "DE", "de": "DE",
    "austria": "AT", "österreich": "AT", "oesterreich": "AT", "at": "AT",
    "switzerland": "CH", "schweiz": "CH", "suisse": "CH", "ch": "CH",
    "netherlands": "NL", "the netherlands": "NL", "nederland": "NL", "nl": "NL",
    "france": "FR", "fr": "FR",
    "usa": "US", "us": "US", "united states": "US", "united states of america": "US",
    "united kingdom": "GB", "uk": "GB", "great britain": "GB", "gb": "GB",
}

_PREFIX_CODES = {"d": "DE", "de": "DE", "a": "AT", "at": "AT", "ch": "CH",
                 "f": "FR", "fr": "FR", "nl": "NL"}
_POSTAL_PREFIX = re.compile(r"(?<![A-Za-z])(DE|D|AT|A|CH|FR|F|NL)\s?-\s?(?=\d{4})", re.I)

_UNIT = re.compile(
    r"(?:^|(?<=[\s,]))"
    r"(?:(?:apartment|appartement|wohnung|suite|unit|flat|appt|apt|app|whg|ste|top|tür|tuer)"
    r"\.?\s*|#\s*)"
    r"(\d+\s?[a-z]?|[a-z])(?=$|[\s,])",
    re.I,
)

_POSTAL_GB = re.compile(r"\b([A-Z]{1,2}\d[A-Z\d]?)\s?(\d[A-Z]{2})\b", re.I)
_POSTAL_NL = re.compile(r"(?<![\d-])(\d{4})\s?([A-Z]{2})(?![.\w])", re.I)
_POSTAL_ZIP = re.compile(r"(?<![\d-])\d{5}(?:-\d{4})?(?![\d-])")
_POSTAL_4 = re.compile(r"(?<![\d-])\d{4}(?![\d-])")

_STATE_NAMES = {name.casefold(): code for code, name in US_STATES.items()}
_STATE = re.compile(
    r"(?:^|(?<=[\s,]))("
    + "|".join(sorted(map(re.escape, [*_STATE_NAMES, *map(str.lower, US_STATES)]), key=len,
                      reverse=True))
    + r")\s*$",
    re.I,
)

_TRAILING_ABBREVIATIONS = {
    "st": "Street", "ave": "Avenue", "blvd": "Boulevard", "rd": "Road", "dr": "Drive",
    "ln": "Lane", "ct": "Court", "cl": "Close", "gdns": "Gardens", "cres": "Crescent",
    "str": "Straße", "pl": "Platz",
}
_LEADING_ABBREVIATIONS = {"av": "Avenue", "bd": "Boulevard", "pl": "Place"}
_ENGLISH_STREET_TYPES = {
    "street", "avenue", "boulevard", "road", "drive", "lane", "court", "close",
    "gardens", "crescent", "way", "st", "ave", "blvd", "rd", "dr", "ln", "ct", "cl",
    "gdns", "cres",
}
_JOINED_STR = re.compile(r"(?<=\w{2})str\.?$", re.I)
_JOINED_PL = re.compile(r"(?<=\w{3})pl\.$", re.I)

_NUMBER_FIRST = re.compile(r"^(\d+[a-z]?(?:-\d+)?)\s+(\D.*)$", re.I)
_NUMBER_LAST = re.compile(r"^(.*?[^\d\s-])\s*(\d+(?:\s?[a-z])?(?:\s?-\s?\d+)?)$", re.I)

_CITY_STARTERS = {"bad", "sankt", "st.", "den", "le", "la", "san", "santa", "new", "los"}


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip(" ,")


def _extract_country(segments: list[str]) -> str | None:
    """Remove a country written as its own segment or as the last words of the text."""
    if not segments:
        return None
    if len(segments) > 1 and segments[-1].casefold() in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[segments.pop().casefold()]
    tokens = segments[-1].split()
    for size in (3, 2, 1):
        if len(tokens) > size:
            candidate = " ".join(tokens[-size:]).casefold()
            if candidate in COUNTRY_ALIASES:
                segments[-1] = " ".join(tokens[:-size])
                return COUNTRY_ALIASES[candidate]
    return None


def _find_postal(segments: list[str]) -> tuple[int, re.Match, str] | None:
    """Locate the postal code. Returns (segment index, match, kind)."""
    for kind, pattern in (("gb", _POSTAL_GB), ("nl", _POSTAL_NL)):
        for index, segment in enumerate(segments):
            match = pattern.search(segment)
            if match:
                return index, match, kind

    for pattern in (_POSTAL_ZIP, _POSTAL_4):
        candidates = [
            (index, match)
            for index, segment in enumerate(segments)
            for match in pattern.finditer(segment)
        ]
        if not candidates:
            continue
        # A US house number can also have five digits; the ZIP is the one after a state.
        for index, match in candidates:
            if _STATE.search(segments[index][: match.start()]):
                return index, match, "us"
        index, match = candidates[-1]
        return index, match, "continental"
    return None


def _split_street_and_city(line: str) -> tuple[str, str]:
    """Split "12 High St Leeds" into street line and city at the street type."""
    tokens = line.split()
    for i in range(2, len(tokens) - 1):
        if tokens[i].rstrip(".").casefold() in _ENGLISH_STREET_TYPES:
            return " ".join(tokens[: i + 1]), " ".join(tokens[i + 1:])
    return " ".join(tokens[:-1]), tokens[-1]


def _split_city_and_street(line: str) -> tuple[str, str]:
    """Split "Berlin Hauptstr. 12" (city first, no separator) into city and street line."""
    tokens = line.split()
    # A single letter after the number is a house-number suffix ("12 a"), not a street.
    for i in range(1, len(tokens) - 1):
        if tokens[i][0].isdigit() and len(tokens[i + 1]) > 1:
            return " ".join(tokens[:i]), " ".join(tokens[i:])
    size = 2 if tokens[0].casefold() in _CITY_STARTERS and len(tokens) > 3 else 1
    return " ".join(tokens[:size]), " ".join(tokens[size:])


def _expand_street(street: str, dutch: bool) -> str:
    tokens = street.split()
    if not tokens:
        return street
    last = tokens[-1].rstrip(".").casefold()
    if len(tokens) > 1 and last in _TRAILING_ABBREVIATIONS:
        tokens[-1] = _TRAILING_ABBREVIATIONS[last]
    elif _JOINED_STR.search(tokens[-1]):
        tokens[-1] = _JOINED_STR.sub("straat" if dutch else "straße", tokens[-1])
    elif _JOINED_PL.search(tokens[-1]):
        tokens[-1] = _JOINED_PL.sub("platz", tokens[-1])
    first = tokens[0].rstrip(".").casefold()
    if len(tokens) > 1 and first in _LEADING_ABBREVIATIONS:
        tokens[0] = _LEADING_ABBREVIATIONS[first]
    return " ".join(tokens)


def _pick_street(segments: list[str]) -> tuple[str, str | None]:
    """Take the first leftover segment that looks like a street with a house number."""
    for segment in segments:
        match = _NUMBER_FIRST.match(segment)
        if match:
            return match.group(2), match.group(1)
        match = _NUMBER_LAST.match(segment)
        if match:
            return match.group(1), match.group(2)
    return segments[-1], None


def parse_address(text: str) -> Fields:
    """Parse one address. Fields that cannot be found are None."""
    fields = empty_fields()

    # A unit sits mid-line ("12 Main St Apt 4 Springfield"), so the comma marks a boundary.
    unit = _UNIT.search(text)
    if unit:
        fields["unit"] = re.sub(r"\s", "", unit.group(1))
        text = text[: unit.start()] + ", " + text[unit.end():]

    prefix = _POSTAL_PREFIX.search(text)
    if prefix:
        fields["country"] = _PREFIX_CODES[prefix.group(1).casefold()]
        text = text[: prefix.start()] + text[prefix.end():]

    segments = [s for s in (_clean(part) for part in re.split(r"[\n,;]+", text)) if s]
    country = _extract_country(segments)
    fields["country"] = fields["country"] or country

    rest: list[str] = segments
    postal = _find_postal(segments)
    kind = None
    if postal:
        index, match, kind = postal
        segment = segments[index]
        before, after = _clean(segment[: match.start()]), _clean(segment[match.end():])
        others_before, others_after = segments[:index], segments[index + 1:]

        if kind in ("gb", "nl"):
            fields["postal_code"] = f"{match.group(1)} {match.group(2)}".upper()
        else:
            fields["postal_code"] = match.group(0)

        if kind == "us":
            state = _STATE.search(before)
            token = state.group(1).casefold()
            fields["state"] = _STATE_NAMES.get(token, token.upper())
            before = _clean(before[: state.start()])

        if kind in ("us", "gb"):
            if before and not others_before and len(before.split()) >= 3:
                street_line, city = _split_street_and_city(before)
                others_before = [street_line]
            elif before:
                city = before
            else:
                city = others_before.pop() if others_before else None
            fields["city"] = city
            rest = others_before + others_after
        else:
            if before:
                others_before.append(before)
            rest = others_before + others_after
            if after and not rest and len(after.split()) >= 3:
                after, street_line = _split_city_and_street(after)
                rest = [street_line]
            fields["city"] = after or None
    elif len(segments) > 1:
        fields["city"] = segments[-1]
        rest = segments[:-1]

    if rest:
        street, number = _pick_street(rest)
        if number:
            fields["house_number"] = re.sub(r"\s", "", number).lower()
        dutch = kind == "nl" or fields["country"] == "NL"
        fields["street"] = _expand_street(_clean(street), dutch)

    return fields


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        raise SystemExit('usage: python -m address_parser.baseline "<address>"')
    print(json.dumps(parse_address(args[0]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

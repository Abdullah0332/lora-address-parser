"""Synthetic address generator: a clean address from the lexicon, rendered with seeded noise."""

from __future__ import annotations

import argparse
import json
import random
import string
import unicodedata
from pathlib import Path
from typing import Iterator, Sequence, TypeVar

from .lexicon import EXTRA_LINES, GB_POSTCODE_AREAS, LOCALES, RECIPIENTS, Locale
from .schema import US_STATES, Fields, empty_fields

SPLITS = ("train", "val", "test")

HELD_OUT_EVERY = 4

P_ABBREVIATE = 0.45  # given that the street type has an abbreviation
P_TRANSLITERATE = 0.12  # given that the locale has non-ASCII letters
P_TYPO = 0.08
P_UNIT = 0.20  # given that the locale has unit labels
P_EXTRA_SPACES = 0.10
P_LOCALITY_FIRST = 0.08
P_COMPACT_POSTAL = 0.25
P_STATE_NAME = 0.20
P_RECIPIENT = 0.30
P_EXTRA_LINE = 0.10
P_GLUED_NUMBER = 0.08
P_NO_POSTAL = 0.05
CASE_WEIGHTS = {"as_written": 0.80, "upper": 0.12, "lower": 0.08}
LAYOUT_WEIGHTS = {"multiline": 0.40, "comma": 0.40, "single_line": 0.20}
COUNTRY_WEIGHTS = {"omitted": 0.50, "name": 0.42, "prefix": 0.08}

_GERMAN_TRANSLITERATION = str.maketrans(
    {"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue"}
)

T = TypeVar("T")


def pool_for_split(items: Sequence[T], split: str) -> list[T]:
    """Return the lexicon entries a split may use (test pool is held out)."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    held_out = [x for i, x in enumerate(items) if i % HELD_OUT_EVERY == HELD_OUT_EVERY - 1]
    if split == "test":
        return held_out
    return [x for i, x in enumerate(items) if i % HELD_OUT_EVERY != HELD_OUT_EVERY - 1]


def transliterate(text: str, style: str) -> str:
    """Rewrite non-ASCII letters the way people do on a keyboard without them."""
    if style == "german":
        return text.translate(_GERMAN_TRANSLITERATION)
    if style == "french":
        decomposed = unicodedata.normalize("NFKD", text)
        return "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    raise ValueError(f"unknown transliteration style {style!r}")


def swap_typo(word: str, rng: random.Random) -> str:
    """Swap two neighbouring lower-case letters. Returns the word unchanged if it has none."""
    positions = [
        i
        for i in range(1, len(word) - 1)
        if word[i].islower() and word[i + 1].islower() and word[i] != word[i + 1]
    ]
    if not positions:
        return word
    i = rng.choice(positions)
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


def _weighted(rng: random.Random, weights: dict[str, float]) -> str:
    return rng.choices(list(weights), weights=list(weights.values()), k=1)[0]


def _postal_code(rng: random.Random, style: str) -> str:
    letters = string.ascii_uppercase
    if style == "digits5":
        return f"{rng.randint(1000, 99999):05d}"
    if style == "digits4":
        return f"{rng.randint(1000, 9999)}"
    if style == "us":
        zip5 = f"{rng.randint(501, 99950):05d}"
        return f"{zip5}-{rng.randint(1, 9999):04d}" if rng.random() < 0.15 else zip5
    if style == "nl":
        return f"{rng.randint(1000, 9999)} {rng.choice(letters)}{rng.choice(letters)}"
    if style == "gb":
        outward = f"{rng.choice(GB_POSTCODE_AREAS)}{rng.randint(1, 20)}"
        return f"{outward} {rng.randint(0, 9)}{rng.choice(letters)}{rng.choice(letters)}"
    raise ValueError(f"unknown postal style {style!r}")


def _house_number(rng: random.Random, locale: Locale) -> str:
    if locale.code == "US":
        return str(rng.randint(1, 19999))
    number = str(rng.randint(1, 199))
    if locale.number_first:
        return number
    roll = rng.random()
    if roll < 0.15:
        return number + rng.choice("abcd")
    if roll < 0.19:
        return f"{number}-{int(number) + 2}"
    return number


def _unit_value(rng: random.Random, label: str) -> str:
    if label in ("Suite", "Ste"):
        return str(rng.randint(1, 9) * 100 + rng.randint(0, 20))
    value = str(rng.randint(1, 40))
    if label in ("Apt", "Unit", "#") and rng.random() < 0.3:
        value += rng.choice("ABCD")
    return value


def generate_record(rng: random.Random, locale: Locale, split: str, record_id: str) -> dict:
    """Generate one messy address with its gold fields and a description of the noise."""
    noise: list[str] = []

    family = rng.choices(locale.families, weights=[len(f.bases) for f in locale.families], k=1)[0]
    base = rng.choice(pool_for_split(family.bases, split))
    street_type = rng.choice(family.types)
    type_full = street_type.full
    city, state = rng.choice(pool_for_split(locale.cities, split))
    postal_code: str | None = _postal_code(rng, locale.postal_style)
    if rng.random() < P_NO_POSTAL:
        postal_code = None
        noise.append("no_postal")
    house_number = _house_number(rng, locale)
    unit_label = unit = None
    if locale.unit_labels and rng.random() < P_UNIT:
        unit_label = rng.choice(locale.unit_labels)
        unit = _unit_value(rng, unit_label)

    if rng.random() < P_TYPO:
        if rng.random() < 0.5:
            noisy = swap_typo(base, rng)
            changed, base = noisy != base, noisy
        else:
            noisy = swap_typo(city, rng)
            changed, city = noisy != city, noisy
        if changed:
            noise.append("typo")

    transliterated = bool(locale.transliteration) and rng.random() < P_TRANSLITERATE
    if transliterated:
        before = (base, type_full, city)
        base = transliterate(base, locale.transliteration)
        type_full = transliterate(type_full, locale.transliteration)
        city = transliterate(city, locale.transliteration)
        if (base, type_full, city) != before:
            noise.append("transliterated")

    gold_street = type_full + base if street_type.prefix else base + type_full

    street_text = gold_street
    if street_type.abbr and rng.random() < P_ABBREVIATE:
        street_text = street_type.compose(base, abbreviated=True)
        noise.append("abbreviated_street")

    number_text = house_number
    if house_number[-1].isalpha() and rng.random() < 0.3:
        number_text = f"{house_number[:-1]} {house_number[-1]}"

    postal_text = postal_code or ""
    if " " in postal_text and rng.random() < P_COMPACT_POSTAL:
        postal_text = postal_code.replace(" ", "")
        noise.append("compact_postal")

    country_style = _weighted(rng, COUNTRY_WEIGHTS)
    if country_style == "prefix" and not (locale.postal_prefix and postal_code):
        country_style = "name"
    country_text = None
    if country_style == "prefix":
        postal_text = locale.postal_prefix + postal_text
        noise.append("country_prefix")
    elif country_style == "name":
        country_text = rng.choice(locale.country_names)
        if transliterated:
            country_text = transliterate(country_text, locale.transliteration)

    state_text = state
    if state and rng.random() < P_STATE_NAME:
        state_text = US_STATES[state]
        noise.append("state_name")

    layout = _weighted(rng, LAYOUT_WEIGHTS)
    if locale.number_first:
        street_line = f"{number_text} {street_text}"
    elif rng.random() < P_GLUED_NUMBER:
        street_line = f"{street_text}{number_text}"
        noise.append("glued_number")
    else:
        street_line = f"{street_text} {number_text}"
    unit_text = None
    if unit:
        unit_text = f"#{unit}" if unit_label == "#" else f"{unit_label} {unit}"

    street_segments = [street_line]
    if unit_text and locale.unit_before_street:
        street_segments = [unit_text, street_line]
    elif unit_text and rng.random() < 0.5:
        street_segments = [f"{street_line} {unit_text}"]
    elif unit_text:
        street_segments = [street_line, unit_text]

    if rng.random() < P_EXTRA_LINE:
        extra = rng.choice(EXTRA_LINES[locale.language])
        if transliterated:
            extra = transliterate(extra, locale.transliteration)
        street_segments.append(extra)
        noise.append("extra_line")

    if locale.code == "US":
        keep_comma = layout != "single_line" and rng.random() < 0.75
        separator = ", " if keep_comma else " "
        locality_segments = [f"{city}{separator}{state_text} {postal_text}".strip()]
    elif locale.code == "GB":
        same_line = rng.random() < 0.5
        locality_segments = [f"{city} {postal_text}".strip()] if same_line else [city, postal_text]
        locality_segments = [segment for segment in locality_segments if segment]
    else:
        locality_segments = [f"{postal_text} {city}".strip()]

    continental = locale.code not in ("US", "GB")
    if continental and rng.random() < P_LOCALITY_FIRST:
        segments = locality_segments + street_segments
        noise.append("locality_first")
    else:
        segments = street_segments + locality_segments
    if country_text:
        segments.append(country_text)
    if rng.random() < P_RECIPIENT:
        style = RECIPIENTS[locale.language]
        recipient = rng.choice(style.patterns).format(
            first=rng.choice(style.first_names), last=rng.choice(style.last_names)
        )
        if transliterated:
            recipient = transliterate(recipient, locale.transliteration)
        segments.insert(0, recipient)
        noise.append("recipient")

    joiner = {"multiline": "\n", "comma": ", ", "single_line": " "}[layout]
    text = joiner.join(segments)

    case = _weighted(rng, CASE_WEIGHTS)
    if case == "upper":
        text = text.upper()
        noise.append("upper_case")
    elif case == "lower":
        text = text.lower()
        noise.append("lower_case")

    if rng.random() < P_EXTRA_SPACES:
        spaces = [i for i, ch in enumerate(text) if ch == " "]
        if spaces:
            i = rng.choice(spaces)
            text = text[:i] + " " + text[i:]
        text = text + " "
        noise.append("extra_spaces")

    fields: Fields = empty_fields()
    fields.update(
        street=gold_street,
        house_number=house_number,
        unit=unit,
        postal_code=postal_code,
        city=city,
        state=state,
        # The country is gold only when the text states it.
        country=locale.code if country_style != "omitted" else None,
    )
    return {
        "id": record_id,
        "text": text,
        "fields": fields,
        "meta": {"locale": locale.code, "layout": layout, "noise": noise},
    }


def generate_split(split: str, n: int, seed: int) -> Iterator[dict]:
    """Yield `n` records for a split. The same arguments always give the same records."""
    rng = random.Random(f"{seed}-{split}")
    weights = [locale.weight for locale in LOCALES]
    for i in range(n):
        locale = rng.choices(LOCALES, weights=weights, k=1)[0]
        yield generate_record(rng, locale, split, f"{split}-{i:06d}")


def write_jsonl(records: Iterator[dict] | list[dict], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic messy addresses.")
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--n-train", type=int, default=8000)
    parser.add_argument("--n-val", type=int, default=500)
    parser.add_argument("--n-test", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args(argv)

    sizes = {"train": args.n_train, "val": args.n_val, "test": args.n_test}
    for split, n in sizes.items():
        path = args.out / f"{split}.jsonl"
        count = write_jsonl(generate_split(split, n, args.seed), path)
        print(f"wrote {count} synthetic records to {path}")


if __name__ == "__main__":
    main()

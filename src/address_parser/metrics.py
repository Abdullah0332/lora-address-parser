"""Field-level exact match metrics."""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Iterable

from .schema import FIELDS, Fields, normalize_value


def field_matches(gold: Fields, predicted: Fields) -> dict[str, bool]:
    """Compare each field after normalisation. Two missing values match."""
    return {
        name: normalize_value(gold.get(name)) == normalize_value(predicted.get(name))
        for name in FIELDS
    }


def score(golds: Iterable[Fields], predictions: Iterable[Fields]) -> dict:
    """Exact match per field, over all records and over those where gold has a value."""
    total = 0
    all_correct = 0
    correct = dict.fromkeys(FIELDS, 0)
    present = dict.fromkeys(FIELDS, 0)
    correct_present = dict.fromkeys(FIELDS, 0)

    for gold, predicted in zip(golds, predictions, strict=True):
        matches = field_matches(gold, predicted)
        total += 1
        all_correct += all(matches.values())
        for name in FIELDS:
            correct[name] += matches[name]
            if normalize_value(gold.get(name)) is not None:
                present[name] += 1
                correct_present[name] += matches[name]

    def ratio(numerator: int, denominator: int) -> float | None:
        return round(numerator / denominator, 4) if denominator else None

    return {
        "records": total,
        "full_record_accuracy": ratio(all_correct, total),
        "fields": {
            name: {
                "accuracy": ratio(correct[name], total),
                "present": present[name],
                "accuracy_present": ratio(correct_present[name], present[name]),
            }
            for name in FIELDS
        },
    }


def score_by_group(
    records: list[dict], predictions: list[Fields], key: Callable[[dict], str]
) -> dict[str, dict]:
    """Run `score` separately for each group of records, e.g. per locale or layout."""
    grouped: dict[str, tuple[list[Fields], list[Fields]]] = defaultdict(lambda: ([], []))
    for record, predicted in zip(records, predictions, strict=True):
        golds, preds = grouped[key(record)]
        golds.append(record["fields"])
        preds.append(predicted)
    return {group: score(golds, preds) for group, (golds, preds) in sorted(grouped.items())}


NO_TAGS = "(none)"


def score_by_tag(
    records: list[dict], predictions: list[Fields], tags: Callable[[dict], list[str]]
) -> dict[str, dict]:
    """Like `score_by_group`, but a record counts in the group of every tag it has."""
    grouped: dict[str, tuple[list[Fields], list[Fields]]] = defaultdict(lambda: ([], []))
    for record, predicted in zip(records, predictions, strict=True):
        for tag in tags(record) or [NO_TAGS]:
            golds, preds = grouped[tag]
            golds.append(record["fields"])
            preds.append(predicted)
    return {tag: score(golds, preds) for tag, (golds, preds) in sorted(grouped.items())}

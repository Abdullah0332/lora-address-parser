"""Score a parser (rules, base model or fine-tuned model) on a JSONL file of addresses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

from .baseline import parse_address
from .generator import read_jsonl
from .metrics import score, score_by_group, score_by_tag
from .schema import FIELDS, Fields

Predictor = Callable[[str], tuple[Fields, bool]]

# Noise that adds text outside every field or removes the postal code the rules anchor on.
HARD_NOISE = {"recipient", "extra_line", "no_postal"}


def _layout_and_difficulty(record: dict) -> str:
    hard = HARD_NOISE & set(record["meta"]["noise"])
    return f"{record['meta']['layout']}, {'hard noise' if hard else 'no hard noise'}"


def baseline_predictor(text: str) -> tuple[Fields, bool]:
    return parse_address(text), True


def evaluate(records: list[dict], predictor: Predictor) -> dict:
    predictions: list[Fields] = []
    invalid = 0
    for record in records:
        fields, valid = predictor(record["text"])
        predictions.append(fields)
        invalid += not valid

    report = score([r["fields"] for r in records], predictions)
    report["invalid_output_rate"] = round(invalid / len(records), 4) if records else None
    report["by_locale"] = score_by_group(records, predictions, lambda r: r["meta"]["locale"])
    report["by_layout"] = score_by_group(records, predictions, lambda r: r["meta"]["layout"])
    report["by_layout_and_difficulty"] = score_by_group(
        records, predictions, _layout_and_difficulty
    )
    report["by_noise"] = score_by_tag(records, predictions, lambda r: r["meta"]["noise"])
    return report


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}"


def format_report(report: dict) -> str:
    """Markdown tables for the terminal and the README."""
    lines = [
        f"records: {report['records']}",
        f"full-record exact match: {_percent(report['full_record_accuracy'])}%",
        f"invalid output rate: {_percent(report['invalid_output_rate'])}%",
        "",
        "| field | accuracy % | records with a value | accuracy % when present |",
        "|---|---|---|---|",
    ]
    for name in FIELDS:
        stats = report["fields"][name]
        lines.append(
            f"| {name} | {_percent(stats['accuracy'])} | {stats['present']} "
            f"| {_percent(stats['accuracy_present'])} |"
        )
    tables = (
        ("locale", "by_locale"),
        ("layout", "by_layout"),
        ("layout, hard noise (recipient, extra_line or no_postal)", "by_layout_and_difficulty"),
        ("noise", "by_noise"),
    )
    for title, key in tables:
        lines += ["", f"| {title} | records | full-record exact match % |", "|---|---|---|"]
        for group, stats in report[key].items():
            lines.append(
                f"| {group} | {stats['records']} | {_percent(stats['full_record_accuracy'])} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate an address parser.")
    parser.add_argument("--data", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--predictor", choices=("baseline", "hf"), default="baseline")
    parser.add_argument("--base-model", default=None, help="Hugging Face model id (hf only)")
    parser.add_argument("--adapter", type=Path, default=None, help="LoRA adapter directory")
    parser.add_argument("--limit", type=int, default=None, help="evaluate the first N records")
    parser.add_argument("--out", type=Path, default=None, help="write the report as JSON")
    args = parser.parse_args(argv)

    records = read_jsonl(args.data)
    if args.limit is not None:
        records = records[: args.limit]

    if args.predictor == "baseline":
        predictor: Predictor = baseline_predictor
        name = "baseline"
    else:
        from .llm import DEFAULT_BASE_MODEL, HFPredictor

        base_model = args.base_model or DEFAULT_BASE_MODEL
        predictor = HFPredictor(base_model, adapter_dir=args.adapter)
        name = f"{base_model} + {args.adapter}" if args.adapter else base_model

    report = {"predictor": name, "data": str(args.data), **evaluate(records, predictor)}
    print(f"predictor: {name}")
    print(format_report(report))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

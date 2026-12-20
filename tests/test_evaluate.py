import json

from address_parser.evaluate import baseline_predictor, evaluate, format_report, main
from address_parser.generator import generate_split, write_jsonl
from address_parser.schema import FIELDS, empty_fields


def test_evaluate_report_structure():
    records = list(generate_split("val", 200, seed=1))
    report = evaluate(records, baseline_predictor)
    assert report["records"] == 200
    assert report["invalid_output_rate"] == 0.0
    assert set(report["fields"]) == set(FIELDS)
    assert sum(group["records"] for group in report["by_locale"].values()) == 200
    assert sum(group["records"] for group in report["by_layout"].values()) == 200
    assert "recipient" in report["by_noise"] and "(none)" in report["by_noise"]


def test_invalid_outputs_are_counted():
    records = list(generate_split("val", 10, seed=1))
    report = evaluate(records, lambda text: (empty_fields(), False))
    assert report["invalid_output_rate"] == 1.0
    assert report["full_record_accuracy"] == 0.0


def test_perfect_predictor_scores_one():
    records = list(generate_split("val", 50, seed=1))
    gold = {r["text"]: r["fields"] for r in records}
    report = evaluate(records, lambda text: (gold[text], True))
    assert report["full_record_accuracy"] == 1.0
    assert "| street | 100.0 |" in format_report(report)


def test_cli_writes_report(tmp_path, capsys):
    data = tmp_path / "test.jsonl"
    out = tmp_path / "results" / "baseline.json"
    write_jsonl(generate_split("test", 100, seed=1), data)
    main(["--data", str(data), "--limit", "40", "--out", str(out)])
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["predictor"] == "baseline"
    assert report["records"] == 40
    assert "full-record exact match" in capsys.readouterr().out

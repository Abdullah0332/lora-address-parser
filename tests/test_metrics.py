import pytest

from address_parser.metrics import field_matches, score, score_by_group, score_by_tag
from address_parser.schema import FIELDS, empty_fields, normalize_value


def fields(**values):
    return {**empty_fields(), **values}


def test_normalize_value():
    assert normalize_value("  Haupt  Straße ") == "haupt strasse"
    assert normalize_value("HAUPTSTRASSE") == normalize_value("Hauptstraße")
    assert normalize_value("") is None
    assert normalize_value("   ") is None
    assert normalize_value(None) is None
    assert normalize_value(12) is None


def test_field_matches_ignores_case_and_treats_missing_as_equal():
    gold = fields(street="Main Street", city="Leeds")
    predicted = fields(street="main  street", city="Bath")
    matches = field_matches(gold, predicted)
    assert matches["street"] and not matches["city"]
    assert matches["unit"]
    assert set(matches) == set(FIELDS)


def test_score_counts():
    golds = [fields(street="A", unit="1"), fields(street="B")]
    predictions = [fields(street="a", unit="2"), fields(street="B")]
    report = score(golds, predictions)
    assert report["records"] == 2
    assert report["full_record_accuracy"] == 0.5
    assert report["fields"]["street"] == {"accuracy": 1.0, "present": 2, "accuracy_present": 1.0}
    assert report["fields"]["unit"] == {"accuracy": 0.5, "present": 1, "accuracy_present": 0.0}
    assert report["fields"]["state"] == {"accuracy": 1.0, "present": 0, "accuracy_present": None}


def test_score_handles_no_records_and_length_mismatch():
    assert score([], [])["full_record_accuracy"] is None
    with pytest.raises(ValueError):
        score([fields()], [])


def test_score_by_group():
    records = [
        {"fields": fields(city="X"), "meta": {"locale": "DE"}},
        {"fields": fields(city="Y"), "meta": {"locale": "US"}},
        {"fields": fields(city="Z"), "meta": {"locale": "US"}},
    ]
    predictions = [fields(city="X"), fields(city="Y"), fields(city="wrong")]
    report = score_by_group(records, predictions, lambda r: r["meta"]["locale"])
    assert list(report) == ["DE", "US"]
    assert report["DE"]["full_record_accuracy"] == 1.0
    assert report["US"]["full_record_accuracy"] == 0.5


def test_score_by_tag_counts_a_record_once_per_tag():
    records = [
        {"fields": fields(city="X"), "meta": {"noise": ["typo", "recipient"]}},
        {"fields": fields(city="Y"), "meta": {"noise": ["typo"]}},
        {"fields": fields(city="Z"), "meta": {"noise": []}},
    ]
    predictions = [fields(city="wrong"), fields(city="Y"), fields(city="Z")]
    report = score_by_tag(records, predictions, lambda r: r["meta"]["noise"])
    assert list(report) == ["(none)", "recipient", "typo"]
    assert report["typo"]["records"] == 2
    assert report["typo"]["full_record_accuracy"] == 0.5
    assert report["recipient"]["full_record_accuracy"] == 0.0
    assert report["(none)"]["full_record_accuracy"] == 1.0

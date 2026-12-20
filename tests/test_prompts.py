import json

from address_parser.prompts import (
    SYSTEM_PROMPT,
    build_messages,
    format_target,
    parse_model_output,
)
from address_parser.schema import FIELDS, empty_fields


def test_build_messages():
    messages = build_messages("  Hauptstr. 1\n10115 Berlin ")
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert messages[1]["content"] == "Hauptstr. 1\n10115 Berlin"
    assert all(name in SYSTEM_PROMPT for name in FIELDS)


def test_format_target_has_fixed_key_order_and_keeps_umlauts():
    fields = {"city": "Köln", "street": "Hauptstraße", "house_number": "1"}
    target = format_target(fields)
    assert tuple(json.loads(target)) == FIELDS
    assert "Köln" in target and "Hauptstraße" in target
    assert json.loads(target)["unit"] is None


def test_target_round_trips_through_the_output_parser():
    fields = {**empty_fields(), "street": "Main Street", "house_number": "12", "country": "US"}
    parsed, valid = parse_model_output(format_target(fields))
    assert valid and parsed == fields


def test_parse_output_with_text_around_the_json():
    output = 'Sure:\n```json\n{"street": "Main Street", "city": "Leeds"}\n``` done'
    parsed, valid = parse_model_output(output)
    assert valid
    assert parsed["street"] == "Main Street" and parsed["city"] == "Leeds"
    assert parsed["postal_code"] is None


def test_parse_output_cleans_values():
    output = '{"house_number": 12, "unit": "", "city": ["x"], "state": true, "extra": "y"}'
    parsed, valid = parse_model_output(output)
    assert valid
    assert parsed["house_number"] == "12"
    assert parsed["unit"] is None and parsed["city"] is None and parsed["state"] is None
    assert set(parsed) == set(FIELDS)


def test_parse_output_reports_invalid_json():
    for output in ("", "no json here", '{"street": "Main', "[1, 2]", '{"a": }'):
        parsed, valid = parse_model_output(output)
        assert not valid
        assert parsed == empty_fields()

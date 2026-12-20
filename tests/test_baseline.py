import pytest

from address_parser.baseline import parse_address
from address_parser.generator import generate_split
from address_parser.metrics import score


def expect(text, **expected):
    parsed = parse_address(text)
    for name, value in expected.items():
        assert parsed[name] == value, f"{name}: {parsed[name]!r} != {value!r} for {text!r}"


def test_german_multiline_with_abbreviation():
    expect(
        "Hauptstr. 12a\n10115 Berlin\nDeutschland",
        street="Hauptstraße", house_number="12a", postal_code="10115", city="Berlin",
        country="DE", unit=None, state=None,
    )


def test_german_country_prefix_and_spaced_house_number():
    expect(
        "Berliner Str. 7 b, D-80331 München",
        street="Berliner Straße", house_number="7b", postal_code="80331", city="München",
        country="DE",
    )


def test_german_single_line_with_unit():
    expect(
        "Lindenweg 3 Whg. 4 04109 Leipzig",
        street="Lindenweg", house_number="3", unit="4", postal_code="04109", city="Leipzig",
        country=None,
    )


def test_german_locality_first_and_range():
    expect(
        "60311 Frankfurt am Main, Goethepl. 12-14",
        street="Goetheplatz", house_number="12-14", postal_code="60311",
        city="Frankfurt am Main",
    )


def test_glued_house_number():
    expect("Schulstr.45\n50667 Köln", street="Schulstraße", house_number="45")
    expect("Schulplatz68-70\n50667 Köln", street="Schulplatz", house_number="68-70")


def test_recipient_and_floor_note_on_their_own_lines_are_ignored():
    expect(
        "c/o Anna Weber\nAm Markt 5\n2. OG\n28195 Bremen",
        street="Am Markt", house_number="5", postal_code="28195", city="Bremen", unit=None,
    )


def test_swiss_and_austrian_four_digit_codes():
    expect("Bahnhofstrasse 1, 9000 St. Gallen, Schweiz",
           street="Bahnhofstrasse", postal_code="9000", city="St. Gallen", country="CH")
    expect("Ringgasse 9 Top 12\nA-1010 Wien",
           street="Ringgasse", house_number="9", unit="12", postal_code="1010", city="Wien",
           country="AT")


def test_dutch_postal_code_is_normalised():
    expect(
        "Kerkstr. 22, 1012ab Amsterdam, Nederland",
        street="Kerkstraat", house_number="22", postal_code="1012 AB", city="Amsterdam",
        country="NL",
    )


def test_french_number_first_and_leading_abbreviation():
    expect(
        "12 Av. Victor Hugo\n75016 Paris\nFrance",
        street="Avenue Victor Hugo", house_number="12", postal_code="75016", city="Paris",
        country="FR",
    )


def test_us_with_unit_state_and_zip_plus_four():
    expect(
        "12345 Main St Apt 4B, Springfield, IL 62704-1234, USA",
        street="Main Street", house_number="12345", unit="4B", postal_code="62704-1234",
        city="Springfield", state="IL", country="US",
    )


def test_us_state_name_and_missing_comma():
    expect(
        "77 Oak Avenue\nChapel Hill North Carolina 27514",
        street="Oak Avenue", house_number="77", city="Chapel Hill", state="NC",
        postal_code="27514", country=None,
    )


def test_us_single_line_splits_city_at_street_type():
    expect(
        "500 Park Ave Salt Lake City UT 84101",
        street="Park Avenue", house_number="500", city="Salt Lake City", state="UT",
    )


def test_gb_postcode_on_its_own_line_and_flat():
    expect(
        "Flat 4, 12 High St\nLeeds\nls14ab\nUK",
        street="High Street", house_number="12", unit="4", postal_code="LS1 4AB",
        city="Leeds", country="GB",
    )


def test_upper_case_input():
    expect(
        "HAUPTSTRASSE 5, 10115 BERLIN, GERMANY",
        street="HAUPTSTRASSE", house_number="5", city="BERLIN", country="DE",
    )


def test_empty_and_unparseable_input_returns_all_fields():
    assert set(parse_address("")) == set(parse_address("???"))
    assert all(value is None for value in parse_address("").values())


@pytest.mark.parametrize("seed", [1, 2])
def test_never_raises_and_stays_above_floor_on_synthetic_data(seed):
    # A regression guard, set below the measured score (see README).
    records = list(generate_split("val", 600, seed=seed))
    clean_layout = [r for r in records if r["meta"]["layout"] != "single_line"]
    overall = score(
        [r["fields"] for r in records], [parse_address(r["text"]) for r in records]
    )
    separated = score(
        [r["fields"] for r in clean_layout], [parse_address(r["text"]) for r in clean_layout]
    )
    assert overall["full_record_accuracy"] > 0.80
    assert separated["full_record_accuracy"] > 0.93

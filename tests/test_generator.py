import random

import pytest

from address_parser.generator import (
    generate_split,
    pool_for_split,
    read_jsonl,
    swap_typo,
    transliterate,
    write_jsonl,
)
from address_parser.lexicon import LOCALES
from address_parser.schema import FIELDS


def test_same_seed_gives_same_records():
    first = list(generate_split("train", 50, seed=1))
    second = list(generate_split("train", 50, seed=1))
    assert first == second


def test_different_seed_or_split_gives_different_records():
    base = [r["text"] for r in generate_split("train", 50, seed=1)]
    assert base != [r["text"] for r in generate_split("train", 50, seed=2)]
    assert base != [r["text"] for r in generate_split("val", 50, seed=1)]


def test_record_shape():
    for record in generate_split("train", 300, seed=3):
        assert set(record) == {"id", "text", "fields", "meta"}
        assert tuple(record["fields"]) == FIELDS
        assert record["text"].strip()
        assert record["fields"]["street"] and record["fields"]["city"]
        assert record["meta"]["layout"] in {"multiline", "comma", "single_line"}


@pytest.mark.parametrize("locale", LOCALES, ids=lambda locale: locale.code)
def test_test_pool_is_disjoint_from_train_pool(locale):
    for items in [locale.cities, *(family.bases for family in locale.families)]:
        train, test = pool_for_split(items, "train"), pool_for_split(items, "test")
        assert train and test
        assert not set(train) & set(test)
        assert pool_for_split(items, "val") == train


def test_test_records_use_only_held_out_cities():
    train_cities = {
        city for locale in LOCALES for city, _ in pool_for_split(locale.cities, "train")
    }
    for record in generate_split("test", 500, seed=5):
        changed = {"typo", "transliterated"} & set(record["meta"]["noise"])
        if not changed:
            assert record["fields"]["city"] not in train_cities


def test_country_is_gold_only_when_the_text_states_it():
    for record in generate_split("train", 500, seed=7):
        fields, meta = record["fields"], record["meta"]
        if fields["country"] is None:
            assert "country_prefix" not in meta["noise"]
        else:
            assert fields["country"] == meta["locale"]


def test_missing_postal_code_is_null_in_gold():
    records = list(generate_split("train", 500, seed=9))
    missing = [r for r in records if "no_postal" in r["meta"]["noise"]]
    assert missing
    assert all(r["fields"]["postal_code"] is None for r in missing)
    assert all(r["fields"]["postal_code"] for r in records if r not in missing)


def test_plain_records_contain_their_gold_values():
    hiding = {"upper_case", "lower_case", "compact_postal", "extra_spaces"}
    for record in generate_split("train", 500, seed=11):
        if hiding & set(record["meta"]["noise"]):
            continue
        fields = record["fields"]
        assert fields["city"] in record["text"]
        assert fields["house_number"].rstrip("abcd") in record["text"]
        if fields["postal_code"]:
            assert fields["postal_code"] in record["text"]


def test_transliterate():
    assert transliterate("Mühlenstraße", "german") == "Muehlenstrasse"
    assert transliterate("Österreich", "german") == "Oesterreich"
    assert transliterate("Allée de l'Église", "french") == "Allee de l'Eglise"
    with pytest.raises(ValueError):
        transliterate("x", "klingon")


def test_swap_typo_swaps_two_neighbouring_letters():
    word = "Bahnhof"
    typo = swap_typo(word, random.Random(0))
    assert typo != word
    assert sorted(typo) == sorted(word)
    assert typo[0] == word[0]
    assert swap_typo("Ab", random.Random(0)) == "Ab"


def test_jsonl_round_trip(tmp_path):
    records = list(generate_split("val", 20, seed=1))
    path = tmp_path / "nested" / "val.jsonl"
    assert write_jsonl(records, path) == 20
    assert read_jsonl(path) == records

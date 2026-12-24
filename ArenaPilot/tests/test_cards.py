"""Vocabulary invariants covering all detector outputs, without loading the graph."""

import json
from pathlib import Path

import pytest

from royalbot import board, cards
from royalbot.hand import COSTS

POLICY = json.loads((Path(cards.__file__).parent / "data" / "policy.json").read_text(encoding="utf-8"))
VOCAB = set(POLICY["vocab"])


def test_all_card_names_are_distinct_and_localised():
    assert set(cards._CARDS) == set(COSTS)
    labels = [cards.ru(k) for k in COSTS]
    assert len(set(labels)) == len(labels)
    assert all(any("А" <= c <= "я" for c in label) for label in labels)


def test_card_ids_and_costs_match_model():
    ids = {slug: cards.card_name(slug) for slug in COSTS}
    assert {k for k, token in ids.items() if token == "unknown"} == {"barbarian-king"}
    assert len(set(ids.values())) == len(ids)
    for slug, token in ids.items():
        if token != "unknown":
            assert f"card:{token}" in VOCAB
            assert POLICY["costs"][token] == COSTS[slug]
        unit = cards.unit_name(slug)
        assert unit == "unknown" or f"unit:{unit}" in VOCAB


def test_every_board_unit_has_a_known_model_token():
    for unit in board.UNITS:
        slug = board._CARDS.get(unit, unit)
        token = cards.unit_name(slug, unit)
        if unit in board._EXCLUDE:
            assert token == "unknown"
        else:
            assert f"unit:{token}" in VOCAB, unit


@pytest.mark.parametrize(
    ("slug", "unit", "card_key", "unit_key"),
    [
        ("furnace", "furnace", "FirespiritHut", "Furnace_rework"),
        ("barbarian-barrel", "", "BarbLog", "Barbarian"),
        ("royal-ghost", "", "Ghost", "Ghost"),
        ("ice-wizard", "ice-wizard", "IceWizard", "IceWizard"),
        ("goblin-cage", "brawler", "GoblinCage", "GoblinBrawler"),
        ("elixir-golem", "elixir-golem-small", "ElixirGolem", "ElixirGolem4"),
        ("mother-witch", "hog", "WitchMother", "VoodooHog"),
        ("spirit-empress", "spirit-empress-mounted", "MergeMaiden", "MergeMaiden_Mounted"),
        ("poison", "", "Poison", "unknown"),
    ],
)
def test_distinct_card_and_unit_names(slug, unit, card_key, unit_key):
    assert cards.card_name(slug) == card_key
    assert cards.unit_name(slug, unit) == unit_key


def test_unknown_or_contradictory_evidence():
    for slug in ("", "unknown", "unseen-card", None):
        assert cards.ru(slug) == cards.card_name(slug) == cards.unit_name(slug) == "unknown"
    assert cards.unit_name("knight", "brawler") == "unknown"
    assert cards.unit_name("knight", "unseen-unit") == "unknown"

"""Tests for the questionnaire scoring, profile mapping and prudential caps."""

from __future__ import annotations

import pytest

from cpb import profiling as p
from cpb.config import PROFILES

# Most aggressive answer for every question (last option).
MAX_ANSWERS = {q.key: len(q.options) - 1 for q in p.QUESTIONS}
MIN_ANSWERS = {q.key: 0 for q in p.QUESTIONS}


def test_weights_sum_to_one_per_dimension() -> None:
    for dim in (p.TOLERANCE, p.CAPACITY):
        total = sum(q.weight for q in p.QUESTIONS if q.dimension == dim)
        assert total == pytest.approx(1.0)


def test_options_are_ordered_and_scored_0_100() -> None:
    for q in p.QUESTIONS:
        points = [o.points for o in q.options]
        assert points == sorted(points), q.key
        assert points[0] >= 0 and points[-1] == 100, q.key


@pytest.mark.parametrize(
    ("score", "profile"),
    [
        (0, "Prudente"),
        (19.99, "Prudente"),
        (20, "Moderato"),
        (39.9, "Moderato"),
        (40, "Bilanciato"),
        (59.9, "Bilanciato"),
        (60, "Dinamico"),
        (79.9, "Dinamico"),
        (80, "Aggressivo"),
        (100, "Aggressivo"),
    ],
)
def test_score_to_profile(score: float, profile: str) -> None:
    assert p.score_to_profile(score) == profile


def test_score_out_of_range() -> None:
    with pytest.raises(ValueError):
        p.score_to_profile(101)
    with pytest.raises(ValueError):
        p.score_to_profile(-1)


def test_extreme_answers() -> None:
    top = p.evaluate(MAX_ANSWERS)
    assert top.score == pytest.approx(100)
    assert top.final_profile == "Aggressivo"
    assert not top.caps
    bottom = p.evaluate(MIN_ANSWERS)
    assert bottom.score == pytest.approx(0)
    assert bottom.final_profile == "Prudente"


def test_score_is_min_of_tolerance_and_capacity() -> None:
    answers = dict(MAX_ANSWERS)
    answers["loss_reaction"] = 0  # tolerance: 0.35*100 + 0.40*0 + 0.25*100 = 60
    result = p.evaluate(answers)
    assert result.tolerance_score == pytest.approx(60.0)
    assert result.capacity_score == pytest.approx(100.0)
    assert result.score == pytest.approx(60.0)
    assert result.binding_dimension == p.TOLERANCE
    assert result.profile_from_score == "Dinamico"
    assert result.final_profile == "Dinamico"


def test_hand_computed_capacity_score() -> None:
    answers = dict(MAX_ANSWERS)
    answers["age"] = 2  # 55 pts x 0.15 = 8.25
    answers["income"] = 1  # 40 pts x 0.20 = 8
    # capacity = 8.25 + 30 (horizon) + 20 (wealth) + 8 + 15 (liquidity) = 81.25
    result = p.evaluate(answers)
    assert result.capacity_score == pytest.approx(81.25)
    assert result.binding_dimension == p.CAPACITY


def test_short_horizon_caps_to_moderato() -> None:
    answers = dict(MAX_ANSWERS)
    answers["horizon"] = 0
    result = p.evaluate(answers)
    # capacity = 100 - 0.30 * 100 = 70 -> Dinamico; the cap then lowers it to Moderato
    assert result.capacity_score == pytest.approx(70.0)
    assert result.profile_from_score == "Dinamico"
    assert result.final_profile == "Moderato"
    assert result.is_capped
    assert any("Orizzonte" in c.rule for c in result.caps)


def test_medium_horizon_caps_to_bilanciato() -> None:
    answers = dict(MAX_ANSWERS)
    answers["horizon"] = 1
    result = p.evaluate(answers)
    assert result.final_profile == "Bilanciato"


def test_high_liquidity_need_caps_to_moderato() -> None:
    answers = dict(MAX_ANSWERS)
    answers["liquidity"] = 0
    assert p.evaluate(answers).final_profile == "Moderato"
    answers["liquidity"] = 1
    assert p.evaluate(answers).final_profile == "Bilanciato"


def test_low_loss_capacity_caps() -> None:
    answers = dict(MAX_ANSWERS)
    answers["wealth_share"] = 0
    assert p.evaluate(answers).final_profile == "Bilanciato"
    answers["income"] = 0
    result = p.evaluate(answers)
    assert result.final_profile == "Moderato"
    assert any("capacità" in c.rule for c in result.caps)
    only_income = dict(MAX_ANSWERS)
    only_income["income"] = 0
    assert p.evaluate(only_income).final_profile == "Bilanciato"


def test_no_experience_caps_to_bilanciato() -> None:
    answers = dict(MAX_ANSWERS)
    answers["experience"] = 0
    assert p.evaluate(answers).final_profile == "Bilanciato"


def test_caps_never_increase_the_profile() -> None:
    result = p.evaluate(MIN_ANSWERS)
    assert result.caps  # many caps triggered...
    assert result.final_profile == "Prudente"  # ...but the profile stays the most prudent
    assert not result.is_capped


def test_final_profile_is_never_riskier_than_any_component() -> None:
    import itertools

    keys = [q.key for q in p.QUESTIONS]
    # Sample a grid of answer combinations (first and last options + middle) for robustness.
    choices = [sorted({0, len(q.options) // 2, len(q.options) - 1}) for q in p.QUESTIONS]
    for combo in itertools.islice(itertools.product(*choices), 0, None, 7):
        answers = dict(zip(keys, combo, strict=True))
        r = p.evaluate(answers)
        idx = p.profile_index(r.final_profile)
        assert idx <= p.profile_index(r.profile_from_tolerance)
        assert idx <= p.profile_index(r.profile_from_capacity)
        for cap in r.caps:
            assert idx <= p.profile_index(cap.max_profile)


def test_missing_or_invalid_answers() -> None:
    answers = dict(MAX_ANSWERS)
    del answers["age"]
    with pytest.raises(ValueError, match="mancanti"):
        p.evaluate(answers)
    bad = dict(MAX_ANSWERS)
    bad["age"] = 99
    with pytest.raises(ValueError, match="non valida"):
        p.evaluate(bad)


def test_more_prudent_and_index() -> None:
    assert p.more_prudent("Dinamico", "Moderato") == "Moderato"
    assert p.more_prudent("Prudente", "Aggressivo") == "Prudente"
    assert [p.profile_index(x) for x in PROFILES] == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        p.profile_index("Spericolato")


def test_explain_mentions_caps_and_drivers() -> None:
    answers = dict(MAX_ANSWERS)
    answers["horizon"] = 0
    lines = p.explain(p.evaluate(answers))
    text = " ".join(lines)
    assert "Vincoli prudenziali" in text
    assert "Moderato" in text
    assert "più rischio" in text


def test_override_warning() -> None:
    assert p.override_warning("Bilanciato", "Bilanciato") is None
    up = p.override_warning("Moderato", "Aggressivo")
    assert up is not None and "più rischioso" in up
    down = p.override_warning("Dinamico", "Prudente")
    assert down is not None and "più prudente" in down


def test_contribution_direction() -> None:
    result = p.evaluate(MAX_ANSWERS)
    assert all(c.direction == "aumenta il profilo" for c in result.contributions)
    result = p.evaluate(MIN_ANSWERS)
    assert all(c.direction == "riduce il profilo" for c in result.contributions)

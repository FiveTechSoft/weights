"""Round 61: sealed-set freezing, forced-choice counts, verdict rule."""
import pytest

from engine import sealed_accuracy as sa

ITEMS = [
    {"prompt": "The capital of Peru is", "correct": "Lima",
     "wrong": "Arequipa"},
    {"prompt": "The chemical symbol for gold is", "correct": "Au",
     "wrong": "Ag"},
]


def test_seal_is_stable_and_content_sensitive():
    assert sa.seal_items(ITEMS) == sa.seal_items([dict(i) for i in ITEMS])
    changed = [dict(ITEMS[0], wrong="Cusco"), ITEMS[1]]
    assert sa.seal_items(changed) != sa.seal_items(ITEMS)
    assert len(sa.seal_items(ITEMS)) == 64


def test_seal_rejects_duplicates_and_degenerate_items():
    with pytest.raises(ValueError, match="repeats prompt"):
        sa.seal_items(ITEMS + [ITEMS[0]])
    with pytest.raises(ValueError, match="correct == wrong"):
        sa.seal_items([{"prompt": "p", "correct": "x", "wrong": "x"}])
    with pytest.raises(ValueError, match="non-empty"):
        sa.seal_items([{"prompt": "p", "correct": " ", "wrong": "x"}])
    with pytest.raises(ValueError, match="at least one"):
        sa.seal_items([])


def test_forced_choice_strict_win_tie_is_wrong():
    assert sa.forced_choice_counts([(-1.0, -2.0), (-3.0, -3.0),
                                    (-5.0, -1.0)]) == (1, 3)
    with pytest.raises(ValueError, match="not finite"):
        sa.forced_choice_counts([(float("nan"), -1.0)])


def test_verdict_positive_only_when_both_halves_hold():
    verdict = sa.accuracy_verdict(
        base_target=(5, 40), gated_target=(15, 40),
        control_target_mean=6.0,
        base_retention=(38, 40), ungated_retention=(35, 40),
        gated_retention=(37, 40))
    assert verdict == {"target_ok": True, "retention_ok": True,
                       "positive": True}


def test_verdict_target_gain_below_margin_or_controls_fails():
    small = sa.accuracy_verdict(
        base_target=(5, 40), gated_target=(8, 40),
        control_target_mean=6.0,
        base_retention=(38, 40), ungated_retention=(35, 40),
        gated_retention=(37, 40))
    assert not small["target_ok"] and not small["positive"]
    controls = sa.accuracy_verdict(
        base_target=(5, 40), gated_target=(15, 40),
        control_target_mean=15.0,
        base_retention=(38, 40), ungated_retention=(35, 40),
        gated_retention=(37, 40))
    assert not controls["target_ok"]


def test_verdict_retention_loss_or_below_ungated_fails():
    loss = sa.accuracy_verdict(
        base_target=(5, 40), gated_target=(15, 40),
        control_target_mean=6.0,
        base_retention=(38, 40), ungated_retention=(30, 40),
        gated_retention=(35, 40))
    assert loss["target_ok"] and not loss["retention_ok"]
    below = sa.accuracy_verdict(
        base_target=(5, 40), gated_target=(15, 40),
        control_target_mean=6.0,
        base_retention=(38, 40), ungated_retention=(38, 40),
        gated_retention=(37, 40))
    assert not below["retention_ok"]


def test_verdict_rejects_mismatched_totals():
    with pytest.raises(ValueError, match="target totals differ"):
        sa.accuracy_verdict(
            base_target=(5, 40), gated_target=(15, 39),
            control_target_mean=6.0,
            base_retention=(38, 40), ungated_retention=(35, 40),
            gated_retention=(37, 40))

"""Ronda 67: el gradiente de un paso, y un mundo sin direccion de olor."""
from engine.seed_organism import (AbsoluteSmellOrganism, GradientOrganism,
                                  live_in_intensity_world, live_in_world)


def test_repeats_if_it_approached_turns_if_it_moved_away():
    org = GradientOrganism(seed=0)
    org._last_approach = 1
    assert org.act((1, 1, 0)) == 1
    org.live_one_step((1, 1, 0), 1, ate=False, hurt=False, approach=-1)
    assert org.act((-1, 0, 0)) == -1  # se alejo: gira


def test_flees_sensed_danger():
    org = GradientOrganism(seed=0)
    assert org.act((1, 1, 1)) == -1
    assert org.act((-1, 0, -1)) == 1


def test_gradient_lives_all_levels_without_pain():
    total_alive = 0
    for level in range(1, 6):
        runs = [live_in_world(GradientOrganism(seed=s), level=level,
                              steps=1000, seed=s) for s in range(10)]
        total_alive += sum(r["alive"] for r in runs)
        assert sum(r["pains"] for r in runs) == 0
    assert total_alive == 50  # la 65: 29/50; la 66: 48/50 con dolor


def test_gradient_crosses_the_lying_smell():
    runs = [live_in_world(GradientOrganism(seed=s), level=5, steps=1000,
                          seed=s) for s in range(10)]
    assert sum(r["alive"] for r in runs) == 10       # la 65: 1/10
    assert sum(r["meals"] for r in runs) / 10 > 90   # la 66: 29,8


def test_without_direction_change_beats_absolute_smell():
    change = [live_in_intensity_world(GradientOrganism(seed=s),
              steps=1000, seed=s) for s in range(10)]
    absolute = [live_in_intensity_world(AbsoluteSmellOrganism(seed=s),
                steps=1000, seed=s) for s in range(10)]
    assert sum(r["alive"] for r in absolute) == 0
    assert sum(r["meals"] for r in change) > \
        10 * sum(r["meals"] for r in absolute)


def test_methylation_did_not_add_and_is_not_the_default():
    # Puerta declarada no cumplida: el nivel interno come menos que
    # comparar con el paso anterior. Retirado como defecto.
    assert GradientOrganism(seed=0).methylation is False
    with_level = [live_in_intensity_world(
        GradientOrganism(seed=s, methylation=True), steps=1000, seed=s)
        for s in range(10)]
    without = [live_in_intensity_world(GradientOrganism(seed=s),
               steps=1000, seed=s) for s in range(10)]
    assert sum(r["meals"] for r in with_level) < \
        sum(r["meals"] for r in without)


def test_traits_are_heritable_and_mutable():
    org = GradientOrganism(seed=0)
    children = [org.mutate() for _ in range(20)]
    assert all(abs(c.adapt_rate - 0.2) <= 0.05 for c in children)
    assert len({round(c.adapt_rate, 6) for c in children}) > 1
    assert all(0.01 <= c.adapt_rate <= 0.9 for c in children)
    assert all(c.deadband >= 0.0 for c in children)


def test_intensity_world_gives_no_direction():
    from engine.seed_organism import IntensityWorld
    sense = IntensityWorld(seed=0).sense()
    assert len(sense) == 2          # intensidad y peligro, nada mas
    assert sense[0] > 0

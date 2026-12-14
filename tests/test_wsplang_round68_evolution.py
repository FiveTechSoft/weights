"""Ronda 68: seleccion sobre rasgos mutables del GradientOrganism."""
from engine.seed_organism import (GradientOrganism, evolve_population,
                                  live_in_world)


def test_default_traits_are_round67_behaviour():
    org = GradientOrganism(seed=0)
    assert org.smell_pull == 0.0 and org.flee_weight == 1.0
    assert org.persist == 0.0
    runs = [live_in_world(GradientOrganism(seed=s), level=5,
                          steps=1000, seed=s) for s in range(10)]
    assert sum(r["alive"] for r in runs) == 10
    assert sum(r["pains"] for r in runs) == 0


def test_smell_pull_and_flee_and_persist_act():
    nose = GradientOrganism(seed=0, smell_pull=1.0)
    nose._dir = -1
    assert nose.act((1, 0, 0)) == 1        # la nariz tira siempre
    brave = GradientOrganism(seed=0, flee_weight=0.0)
    brave.hunger = 0.5
    assert brave.act((1, 0, 1)) == 1       # con hambre, no huye
    stubborn = GradientOrganism(seed=0, persist=2.0)
    stubborn._last_approach = -1
    assert stubborn.act((0, 0, 0)) == 1    # aguanta el primer paso malo
    assert stubborn.act((0, 0, 0)) == 1
    assert stubborn.act((0, 0, 0)) == -1   # al tercero, gira


def test_mutate_changes_traits_within_bounds():
    org = GradientOrganism(seed=0)
    children = [org.mutate() for _ in range(50)]
    assert all(0.0 <= c.smell_pull <= 1.0 for c in children)
    assert all(0.0 <= c.flee_weight <= 1.0 for c in children)
    assert all(0.0 <= c.persist <= 4.0 for c in children)
    assert len({round(c.smell_pull, 6) for c in children}) > 1
    clone = org.clone()
    assert clone.traits() == org.traits()


def test_evolution_is_deterministic_and_learns_in_lying_world():
    schedule = [("nivel", 5)] * 20
    a = evolve_population(schedule, seed=0)
    b = evolve_population(schedule, seed=0)
    assert a["history"][-1]["meals"] == b["history"][-1]["meals"]
    # La poblacion inicial come poco; tras seleccionar, mas, y la
    # nariz deja de tirar donde el olor miente.
    assert a["history"][-1]["meals"] > a["history"][0]["meals"]
    assert a["history"][-1]["traits"]["smell_pull"] < \
        a["history"][0]["traits"]["smell_pull"]


def test_selection_without_mutation_cannot_invent_traits():
    schedule = [("nivel", 2)] * 20
    sel = evolve_population(schedule, seed=0, mutation=False)
    evo = evolve_population(schedule, seed=0)
    # Sin mutacion ningun rasgo supera el rango inicial declarado;
    # con mutacion, el tiron del olor puede crecer mas alla.
    assert max(t["smell_pull"] for t in sel["final_traits"]) <= 0.6
    assert evo["history"][-1]["traits"]["smell_pull"] > \
        sel["history"][-1]["traits"]["smell_pull"]


def test_mutation_without_selection_does_not_learn():
    schedule = [("nivel", 5)] * 20
    drift = evolve_population(schedule, seed=0, selection=False)
    evo = evolve_population(schedule, seed=0)
    assert drift["history"][-1]["meals"] < evo["history"][-1]["meals"]

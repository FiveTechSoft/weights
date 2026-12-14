"""Ronda 66: el hambre ensena a arriesgar. Con hambre, el olor tira mas."""
from engine.seed_organism import HungryOrganism, Organism, live_in_world


def _cautious(cls, hunger):
    org = cls(seed=0, curiosity=0.0)
    org.hunger = hunger
    sense = (1, 1, 1)  # comida al este, peligro cerca
    org._tried = {(sense, a) for a in (-1, 0, 1)}
    org.trace = {(sense, 1): [-0.05, 1],   # ir dolio una vez
                 (sense, 0): [0.0, 1],     # quedarse, ni fu ni fa
                 (sense, -1): [-0.1, 1]}   # alejarse, peor
    return org, sense


def test_satiated_the_trace_rules_and_it_waits():
    org, sense = _cautious(HungryOrganism, hunger=0.0)
    assert org.act(sense) == 0


def test_hungry_the_smell_pulls_and_it_risks():
    org, sense = _cautious(HungryOrganism, hunger=0.9)
    assert org.act(sense) == 1


def test_round65_organism_unchanged_by_hunger():
    org, sense = _cautious(Organism, hunger=0.9)
    assert org.act(sense) == 0  # la 65 espera aunque se muera de hambre


def test_quarters_show_how_it_learns_during_life():
    result = live_in_world(Organism(seed=0), level=1, steps=1000, seed=0)
    quarters = result["steps_per_meal_quarters"]
    assert len(quarters) == 4
    assert quarters[-1] < quarters[0]  # aprende: tarda menos al final


def test_hungry_organism_lives_where_round65_broke():
    runs = [live_in_world(HungryOrganism(seed=s), level=4, steps=1000,
                          seed=s) for s in range(10)]
    assert sum(r["alive"] for r in runs) >= 7        # la 65: 4/10
    assert sum(r["meals"] for r in runs) / 10 >= 49  # la 65: 24,5
    # Pero se hace mucho dano: la puerta declarada (<=25) no se cumple.
    assert sum(r["pains"] for r in runs) / 10 > 25


def test_hungry_organism_survives_the_lying_smell_better():
    runs = [live_in_world(HungryOrganism(seed=s), level=5, steps=1000,
                          seed=s) for s in range(10)]
    assert sum(r["alive"] for r in runs) >= 3  # la 65: 1/10


def test_smell_pull_is_a_trait_that_can_mutate():
    org = HungryOrganism(seed=0)
    assert org.smell_pull == 0.1
    children = [org.mutate() for _ in range(20)]
    # Parecidos, no iguales: el rasgo se hereda con variacion.
    assert all(abs(c.smell_pull - 0.1) <= 0.02 for c in children)
    assert len({round(c.smell_pull, 6) for c in children}) > 1
    assert all(c.smell_pull >= 0.0 for c in children)


def test_without_the_trait_it_waits_like_round65():
    org, sense = _cautious(HungryOrganism, hunger=0.9)
    org.smell_pull = 0.0  # una mutacion que apaga el tiron del olor
    assert org.act(sense) == 0

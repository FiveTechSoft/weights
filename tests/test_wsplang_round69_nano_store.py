"""Ronda 69: primer nano LLM de la semilla, almacen contable entero."""
import random

from engine.nano_store import FullMemoryStore, NanoStore, RulesOnlyStore


def _counting(n=1500, step=1):
    return [(i * step) % 10 for i in range(n)]


def test_learns_counting_and_predicts_from_store_only():
    store = NanoStore().learn(_counting())
    frozen = NanoStore.from_bytes(store.to_bytes())
    assert frozen.surprise_bits(_counting(200), [9]) < 0.2


def test_serialization_roundtrip_keeps_prediction():
    store = NanoStore().learn(_counting(step=3))
    frozen = NanoStore.from_bytes(store.to_bytes())
    for ctx in [(0,), (3, 6), (1, 4, 7)]:
        a, b = store.predict(ctx), frozen.predict(ctx)
        assert max(range(10), key=lambda s: a[s]) == max(range(10), key=lambda s: b[s])


def test_does_not_invent_order_in_random():
    rng = random.Random(7)
    stream = [rng.randrange(10) for _ in range(2000)]
    frozen = NanoStore.from_bytes(NanoStore().learn(stream[:1500]).to_bytes())
    assert frozen.surprise_bits(stream[1500:], stream[1497:1500]) > 3.0


def test_rule_written_only_with_evidence():
    store = NanoStore().learn([1, 2] * 5)
    assert not store.rules
    store = NanoStore().learn([1, 2] * 100)
    assert store.rules.get((1,)) == 2


def test_edit_rule_is_local():
    store = NanoStore().learn(_counting())
    before = {c: max(range(10), key=lambda s: store.predict((c,))[s])
              for c in range(10)}
    store.edit_rule((3,), 9)
    assert max(range(10), key=lambda s: store.predict((3,))[s]) == 9
    for c in range(10):
        if c != 3:
            assert max(range(10), key=lambda s: store.predict((c,))[s]) == before[c]


def test_rule_decays_when_world_contradicts():
    store = NanoStore().learn([1, 2] * 100)
    assert store.rules.get((1,)) == 2
    store.learn([1, 5] * 100)
    assert store.rules.get((1,)) != 2


def test_size_is_small_for_simple_world():
    store = NanoStore().learn(_counting())
    assert store.size_bytes() < 1500


def test_comparisons_exist_and_learn():
    for cls in (RulesOnlyStore, FullMemoryStore):
        store = cls().learn(_counting())
        assert store.surprise_bits(_counting(100), [9]) < 0.5

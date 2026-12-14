"""Ronda 70: almacen dormido, no borrar lo desmentido, aparcarlo."""

import random

from engine.nano_dormant import DormantNanoStore
from engine.nano_store import NanoStore


def _paso(step, x, n):
    out = []
    for _ in range(n):
        out.append(x)
        x = (x + step) % 10
    return out


def _rec2(a, b, n):
    out = []
    for _ in range(n):
        out.append(a)
        a, b = b, (a + b) % 10
    return out


def test_sin_dormidas_predice_identico_a_la_69():
    rng = random.Random(7)
    stream = [rng.randrange(10) for _ in range(400)]
    nano = NanoStore().learn(stream)
    dormido = DormantNanoStore().learn(stream)
    assert dormido.dormant_rules == {}
    for ctx in [(1, 2, 3), (9,), (0, 5, 5), ()]:
        assert dormido.predict(ctx) == nano.predict(ctx)


def test_regla_desmentida_duerme_no_se_borra():
    store = DormantNanoStore().learn(_paso(1, 0, 1500))
    assert store.rules
    store.learn(_rec2(1, 1, 1500))
    assert store.dormant_rules  # algo aparco en vez de desaparecer
    for ctx, (symbol, conf) in store.dormant_rules.items():
        assert 0.8 <= conf <= 0.95
        assert symbol == (ctx[-1] + 1) % 10  # la ley vieja, paso 1


def test_dormida_solo_vota_con_firma_de_dos():
    store = DormantNanoStore().learn(_paso(1, 0, 1500))
    store.learn(_rec2(1, 1, 1500))
    # contexto de longitud 1: no es firma, no vota dormida
    solo_uno = [c for c in store.dormant_rules if len(c) == 1]
    if solo_uno:
        ctx = solo_uno[0]
        plain = NanoStore()
        plain.counts = store.counts
        plain.rules = dict(store.rules)
        plain.rule_confidence = dict(store.rule_confidence)
        assert store.predict(ctx) == plain.predict(ctx)


def test_vuelta_verdadera_se_recuerda():
    a = _paso(3, 2, 2000)
    b = _rec2(1, 2, 1500)
    dormido = DormantNanoStore().learn(a[:1500])
    dormido.learn(b)
    # la ley de A continua: sorpresa baja sin reaprender
    assert dormido.surprise_bits(a[1500:], b[-3:]) < 0.5


def test_serializa_dormidas_y_cuentan_bytes():
    store = DormantNanoStore().learn(_paso(1, 0, 1500))
    store.learn(_rec2(1, 1, 1500))
    data = store.to_bytes()
    back = DormantNanoStore.from_bytes(data)
    assert back.dormant_rules == store.dormant_rules
    assert back.size_bytes() == len(data)
    for ctx in [(1, 2), (3, 4, 5), (9, 0)]:
        for got, want in zip(back.predict(ctx), store.predict(ctx)):
            assert abs(got - want) < 1e-2  # cuantizacion int8


def test_edicion_manual_manda_sobre_dormida():
    store = DormantNanoStore().learn(_paso(1, 0, 1500))
    store.learn(_rec2(1, 1, 1500))
    ctx = next(c for c in store.dormant_rules if len(c) >= 2)
    target = (store.dormant_rules[ctx][0] + 1) % 10
    store.edit_rule(ctx, target)
    dist = store.predict(ctx)
    assert max(range(10), key=lambda s: dist[s]) == target


def test_azar_no_inventa_orden():
    rng = random.Random(42)
    train = [rng.randrange(10) for _ in range(1500)]
    test = [rng.randrange(10) for _ in range(500)]
    store = DormantNanoStore().learn(train)
    frozen = DormantNanoStore.from_bytes(store.to_bytes())
    assert frozen.surprise_bits(test, train[-3:]) <= 3.40

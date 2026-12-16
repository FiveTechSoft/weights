"""Consolidar al evento solo en el heredero (ronda 123).

Una frase: el padre consolida a ritmo y el hijo, con el
mapa del padre, consolida al comer o doler.

La 122 probo escribir las reglas tras cada latido en que
come o duele durante toda la vida y fue negativa
(81,7 %): el cobro vino del mapa entrenado consolidando
por evento (pieza_apagada sobre esos bytes 81,7 %) y
encenderla al evaluar compraba aptitud, no vida. Lo que
dejo fue esta pieza. Espejo de la 113, la 115, la 119 y
la 121, reutilizando la pieza de la 122 sin tocarla:
entrenar y guardar es la 107 tal cual, byte a byte
(padre con event_rules apagado, reglas cada 50 latidos
y al guardar); al reconstruir desde esos mismos bytes,
y solo entonces, el heredero escribe las reglas tras
cada latido en que come o duele, si aprende, ademas del
ritmo de cada 50 latidos que no se mueve. Quien no nace
de bytes consolida como la 107. Sin constantes nuevas.
Parametro eval_event_rules: True candidato, False es la
107 tal cual desde los mismos bytes.

Medido en la ronda 123 (3660 pruebas, protocolo 86-97;
puerta 77 repetida): encender solo en el heredero compra
aptitud y no vida. Base107 y pieza_apagada desde los
mismos bytes reproducen la 107 cifra a cifra (88,3 %,
aptitud 13,72, valor200 -9,68, nivel 4 96,60, bytes
3005/3008). El candidato (89,85 escrituras por evento en
bayas) sobrevive lo mismo, 88,3 % (puerta 90 %), come
50,18 con 39,67 dolores, aptitud 15,02 sobre el
gradiente solo (-4,77); herencia mejora apenas y no
pasa (valor200 -9,52 frente a -5,62 del fresh;
dolores200 10,50 frente a 7,82; comidas200 11,48 frente
a 10,02). Sin clase 53,3 % y -43,73, clase revuelta
60,0 % y -30,20: la identidad sigue siendo la causa. El
invertido cruza entero justo en la puerta (90,0 %,
aptitud 2,78). Nivel 4 96,07 (puerta 100), nivel 5
93,52, dolores 1,77/1,45, aptitud 4+5 283,15 frente a
285,29 de base107: en niveles cobra un poco. La 77
entera (0,934, azar 3,381, bytes 924, edicion 100 %/0,
vueltas 0,458/0,186). Veredicto negativo bajo la puerta
pre-declarada: supervivencia, herencia y nivel 4 no
cruzan; bytes, invertido y la 77 si. Consolidar al
evento queda agotado en sus dos formas (toda la vida
81,7 % en la 122, solo heredero 88,3 % como la 107):
sobre el mapa limpio del padre la pieza es neutra en
vida y compra aptitud, sin cruzar ninguna puerta que
faltaba. Siguiente: salir a otro frente.
"""

from __future__ import annotations

from engine.nano_event_rules import (
    EventRulesFitnessStoreOrganism,
    EventRulesIdentityStoreOrganism)


class EvalEventRulesMixin:
    """Padre 107 apagado; heredero consolida al evento."""

    def __init__(self, *args, eval_event_rules: bool = True,
                 **kwargs):
        kwargs.pop("event_rules", None)
        super().__init__(*args, event_rules=False, **kwargs)
        self.eval_event_rules = eval_event_rules

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   eval_event_rules: bool = True, **kwargs):
        """Un recien nacido que enciende la pieza al nacer."""
        kwargs.pop("event_rules", None)
        heir = super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            event_rules=eval_event_rules, **kwargs)
        heir.eval_event_rules = eval_event_rules
        heir.event_rules = eval_event_rules
        return heir


class EvalEventRulesIdentityStoreOrganism(
        EvalEventRulesMixin, EventRulesIdentityStoreOrganism):
    """Bayas 107; solo el heredero consolida al evento."""


class EvalEventRulesFitnessStoreOrganism(
        EvalEventRulesMixin, EventRulesFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

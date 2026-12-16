"""Consolidar al comer o doler (ronda 122).

Una frase: lo que el cuerpo acaba de aprender se vuelve
regla en ese latido, no hasta 49 latidos despues.

Los frentes del nacimiento (108-111), la imaginacion
rebajada (112-113), comer segun el hambre (114-115), el
ritmo del hambre (116/119), la exploracion del heredero
(117-118) y la mirada compuesta (120-121) quedaron
probados sin cruzar la puerta de la 107 (supervivencia
88,3 % puerta 90 %, valor200 -9,68 frente a -5,62, nivel
4 96,60 puerta 100, bytes 3005/3008, invertido cruzando).
Esta ronda sale a otro frente: el ritmo de consolidacion
del almacen. Desde la 78 las reglas se escriben cada 50
latidos y al guardar, igual en un latido vacio que en el
latido en que come o duele.

La pieza, sin tocar clases anteriores, sin op nuevo y sin
constantes nuevas, declarada antes de medir en
round122/PLAN.md: organismo de la 107 entero y una sola
cosa cambia, tras cada latido en que come o duele, si
aprende, el almacen escribe sus reglas en ese momento,
ademas del ritmo de cada 50 latidos y del cierre al
guardar, que no se mueven. Actua toda la vida, en el
entrenamiento del padre y en la evaluacion del heredero:
una forma de consolidar, no de heredar. Las escrituras
por evento se cuentan como dosis, estado vivo no
serializado. Parametro event_rules: True candidato,
False es la 107 tal cual.

Medido en la ronda 122 (4020 pruebas, protocolo 86-97;
puerta 77 repetida): consolidar al comer o doler cobra
vida. Base107 apagada reproduce la 107 cifra a cifra
(88,3 %, aptitud 13,72, valor200 -9,68, nivel 4 96,60,
bytes 3005/3008). El candidato (84,35 escrituras por
evento en bayas) sobrevive 81,7 % (puerta 90 %), come
47,35 con 37,00 dolores, aptitud 14,18 sobre el
gradiente solo (-4,77); herencia no pasa (valor200
-10,23 frente a -5,70 del fresh con la pieza;
dolores200 10,83 frente a 7,87; comidas200 11,43 frente
a 10,03). Pieza_apagada, los bytes del candidato
evaluados apagados, sobrevive lo mismo (81,7 %,
aptitud 11,97, valor200 -9,82): el cobro ya venia en el
mapa entrenado consolidando por evento, y encenderla al
evaluar compra aptitud, no vida. Sin clase 65,0 % y
-41,65, clase revuelta 61,7 % y -34,45: la identidad
sigue siendo la causa. El invertido deja de cruzar
entero (81,7 %, aptitud 0,18). Nivel 4 96,28 (puerta
100; nivel 5 95,12, dolores 1,35/1,18; niveles 4+5
aptitud 286,33 frente a 285,29 de base107: en niveles
ayuda un poco). Bytes 3005/3008 y la 77 entera (0,934,
azar 3,381, bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Veredicto negativo bajo la puerta
pre-declarada: supervivencia, herencia, nivel 4 e
invertido no cruzan; bytes y la 77 si. Escribir la regla
en el latido del evento deja un mapa peor: consolidar
pronto no es consolidar bien. Siguiente: la pieza solo
en el heredero sobre el almacen de la 107, o salir a
otro frente.
"""

from __future__ import annotations

from engine.nano_relation_organism import (
    RelationFitnessStoreOrganism,
    RelationIdentityStoreOrganism)


class EventRulesMixin:
    """Escribe las reglas al comer o doler, ademas de a ritmo."""

    def __init__(self, *args, event_rules: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.event_rules = event_rules
        self.event_rule_writes = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   event_rules: bool = True, **kwargs):
        """Un recien nacido que hereda almacen y duda."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            event_rules=event_rules, **kwargs)

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool,
                      approach: int = 0) -> None:
        super().live_one_step(sense, action, ate, hurt,
                              approach)
        if self.event_rules and self.learn and (ate or hurt):
            self.store._write_rules()
            self.event_rule_writes += 1


class EventRulesIdentityStoreOrganism(
        EventRulesMixin, RelationIdentityStoreOrganism):
    """Bayas 107 consolidando al comer o doler."""


class EventRulesFitnessStoreOrganism(
        EventRulesMixin, RelationFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

"""Refrescar la mirada solo en el heredero (ronda 125).

Una frase: el padre imagina a ritmo y el hijo, con el
mapa del padre, refresca la mirada al comer o doler.

La 124 probo invalidar la tabla imaginada tras cada
latido en que come o duele durante toda la vida y fue
negativa (73,3 % frente a 88,3 % de la base107): el
cobro vino del mapa entrenado refrescando (pieza_apagada
sobre esos bytes 76,7 %) y tambien de refrescar al
evaluar sobre ese mapa. Lo que dejo fue esta pieza, la
que la propia 124 pidio. Espejo de la 113, la 115, la
119, la 121 y la 123, reutilizando la pieza de la 124
sin tocarla: entrenar y guardar es la 107 tal cual, byte
a byte (padre con event_gaze apagado, mirada recalculada
al nacer y cada 50 latidos); al reconstruir desde esos
mismos bytes, y solo entonces, el heredero invalida la
tabla imaginada tras cada latido en que come o duele y
la recalcula en la siguiente decision, ademas del ritmo
de cada 50 latidos que no se mueve. Precio entero y
descuento 0,9 de la 91 sin mover. Quien no nace de bytes
mira como la 107. Sin constantes nuevas. Parametro
eval_event_gaze: True candidato, False es la 107 tal
cual desde los mismos bytes.

Medido en la ronda 125 (3660 pruebas, protocolo 86-97;
puerta 77 repetida): encender solo en el heredero cobra
vida tambien sobre el mapa limpio del padre. Base107 y
pieza_apagada desde los mismos bytes reproducen la 107
cifra a cifra (88,3 %, aptitud 13,72, valor200 -9,68,
nivel 4 96,60, bytes 3005/3008). El candidato (85,13
refrescos por evento en bayas) sobrevive 83,3 % (puerta
90 %), come 47,25 con 37,88 dolores, aptitud 13,15
sobre el gradiente solo (-4,77); herencia mejora y no
pasa (valor200 -9,10 frente a -5,62 del fresh;
dolores200 10,32 frente a 7,82; comidas200 11,53
frente a 10,02). Sin clase 55,0 % y -41,83, clase
revuelta 63,3 % y -34,25: la identidad sigue siendo la
causa. El invertido deja de cruzar entero (88,3 %,
aptitud 0,22). Nivel 4 96,55 (puerta 100), nivel 5
94,43, dolores 1,90/1,27, aptitud 4+5 284,65 frente a
285,29 de base107: en niveles cobra un poco. La 77
entera (0,934, azar 3,381, bytes 924, edicion 100 %/0,
vueltas 0,458/0,186). Veredicto negativo bajo la puerta
pre-declarada: supervivencia, herencia, nivel 4 e
invertido no cruzan; bytes y la 77 si. Refrescar la
mirada al evento queda agotado en sus dos formas (toda
la vida 73,3 % en la 124, solo heredero 83,3 %): el
cobro no era solo del mapa entrenado refrescando,
imaginar con el mapa recien tocado por el evento cobra
tambien al heredero. Siguiente: salir a otro frente.
"""

from __future__ import annotations

from engine.nano_event_gaze import (
    EventGazeFitnessStoreOrganism,
    EventGazeIdentityStoreOrganism)


class EvalEventGazeMixin:
    """Padre 107 apagado; heredero refresca la mirada."""

    def __init__(self, *args, eval_event_gaze: bool = True,
                 **kwargs):
        kwargs.pop("event_gaze", None)
        super().__init__(*args, event_gaze=False, **kwargs)
        self.eval_event_gaze = eval_event_gaze

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   eval_event_gaze: bool = True, **kwargs):
        """Un recien nacido que enciende la pieza al nacer."""
        kwargs.pop("event_gaze", None)
        heir = super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            event_gaze=eval_event_gaze, **kwargs)
        heir.eval_event_gaze = eval_event_gaze
        heir.event_gaze = eval_event_gaze
        return heir


class EvalEventGazeIdentityStoreOrganism(
        EvalEventGazeMixin, EventGazeIdentityStoreOrganism):
    """Bayas 107; solo el heredero refresca la mirada."""


class EvalEventGazeFitnessStoreOrganism(
        EvalEventGazeMixin, EventGazeFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

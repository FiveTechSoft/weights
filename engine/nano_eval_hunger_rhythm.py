"""El ritmo del hambre solo en el heredero (ronda 119).

Una frase: el padre siente el hambre al instante y el
hijo, con el mapa del padre, la siente con ritmo.

La 116 probo el hambre sentida a ritmo de medias
durante toda la vida y fue negativa (65,0 %;
pieza_apagada 68,3 %): el cobro venia sobre todo del
mapa entrenado sintiendo con ritmo, y encenderla en el
heredero sobre esos bytes tambien cobraba algo. La 117
salio a la exploracion y la 118 la dejo entre los
extremos (86,7 %); lo que dejo fue esta pieza, la otra
salida de la 117. Espejo de la 113 y la 115: entrenar
y guardar es la 107 tal cual, byte a byte (padre con
hunger_rhythm apagado, la rebaja de la 89 y el empuje
de la 90 leen el hambre corporal instantanea); al
reconstruir desde esos mismos bytes, y solo entonces,
el heredero lleva un hambre sentida que se acerca a la
corporal a medias cada latido, sentida = (sentida +
corporal) / 2 tras cada paso, reutilizando la pieza de
la 116, y la rebaja y el empuje leen la sentida. Nace
igual a la corporal inicial, estado vivo no
serializado; la mirada imaginada no cambia (imaginar
entero, 112) y comer vale 1 como en la 107. Quien no
nace de bytes siente al instante. Sin constantes
nuevas. Parametro eval_hunger_rhythm: True candidato,
False es la 107 tal cual desde los mismos bytes.

Medido en la ronda 119 (4020 pruebas, protocolo 86-97;
puerta 77 repetida): encender solo en el heredero cobra
vida en bayas. Base107 y pieza_apagada desde los mismos
bytes reproducen la 107 cifra a cifra (88,3 %, aptitud
13,72, valor200 -9,68, nivel 4 96,60, bytes
3005/3008). El candidato (apartamiento medio
sentida-corporal 0,0183 en bayas y 0,0065 en niveles)
sobrevive 81,7 % (puerta 90 %), come 50,03 con 41,20
dolores, aptitud 8,47 sobre el gradiente solo (-4,77);
herencia no pasa (valor200 -9,57 frente a -5,62 del
fresh; dolores200 10,57 frente a 7,82; comidas200
11,57 frente a 10,02). Sin clase 58,3 % y -39,50,
clase revuelta 70,0 % y -34,92: la identidad sigue
siendo la causa. El invertido deja de cruzar entero
(85,0 %, aptitud -2,28). Nivel 4 96,52 (puerta 100),
nivel 5 94,23, dolores 1,60/1,10, aptitud 4+5 285,35
frente a 285,29 de base107: en niveles ayuda un poco.
La 77 entera (0,934, azar 3,381, bytes 924, edicion
100 %/0, vueltas 0,458/0,186). Veredicto negativo:
supervivencia, herencia, nivel 4 e invertido no
cruzan; bytes y la 77 si. El ritmo del hambre queda
agotado en sus dos formas (toda la vida 65,0 % en la
116, solo heredero 81,7 %): el pico instantaneo era
informacion tambien para el hijo, no solo para el
mapa del padre. Siguiente: salir del hambre y de la
exploracion a otro frente.
"""

from __future__ import annotations

from engine.nano_hunger_rhythm import (
    HungerRhythmFitnessStoreOrganism,
    HungerRhythmIdentityStoreOrganism)


class EvalHungerRhythmMixin:
    """Padre 107 apagado; heredero siente con ritmo."""

    def __init__(self, *args, eval_hunger_rhythm: bool = True,
                 **kwargs):
        kwargs.pop("hunger_rhythm", None)
        super().__init__(*args, hunger_rhythm=False, **kwargs)
        self.eval_hunger_rhythm = eval_hunger_rhythm

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   eval_hunger_rhythm: bool = True, **kwargs):
        """Un recien nacido que enciende la pieza al nacer."""
        kwargs.pop("hunger_rhythm", None)
        heir = super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            hunger_rhythm=eval_hunger_rhythm, **kwargs)
        heir.eval_hunger_rhythm = eval_hunger_rhythm
        heir.hunger_rhythm = eval_hunger_rhythm
        return heir


class EvalHungerRhythmIdentityStoreOrganism(
        EvalHungerRhythmMixin, HungerRhythmIdentityStoreOrganism):
    """Bayas 107; solo el heredero siente con ritmo."""


class EvalHungerRhythmFitnessStoreOrganism(
        EvalHungerRhythmMixin, HungerRhythmFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

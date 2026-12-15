"""El hambre sentida llega con ritmo (ronda 116).

Una frase: el cuerpo tiene hambre al instante; sentirla
lleva su ritmo, y elegir escucha lo sentido.

Comer segun el hambre quedo agotado en sus dos formas
(114 toda la vida 66,7 %; 115 solo heredero 81,7 %): lo
que dejo la 115 fue atacar el hambre por su ritmo y no
por su valor. El cuerpo no cambia: el hambre corporal
sube 0,005 por paso, comer la pone a 0, doler suma 0,15
y a 1,0 muere, como desde la 65. Lo que cambia es el
ritmo con que esa hambre se siente al elegir. Hasta
ahora la rebaja del dolor (89: precio x (1 - hambre)) y
el empuje a moverse (90: hambre x 0,3) leian el hambre
corporal instantanea: el pico del dolor rebajaba el
dolor al instante y la comida apagaba el empuje al
instante. Ahora el organismo lleva un hambre sentida
que se acerca a la corporal a medias cada latido,
sentida = (sentida + corporal) / 2 tras cada paso, el
mismo ritmo de medias de la sorpresa sostenida (82) y
la confianza (79), sin constantes nuevas. Nace igual a
la corporal inicial, no se serializa y el heredero nace
con la suya. La rebaja y el empuje leen la sentida; la
mirada imaginada no cambia (imaginar entero, como dejo
la 112) y comer vale 1 como en la 107. La pieza actua
toda la vida, en el entrenamiento del padre y en la
evaluacion del heredero: es una fisiologia, no una
herencia. Parametro hunger_rhythm: True candidato,
False es la 107 tal cual (la sentida sigue a la corporal
y nadie la lee).

Medido en la ronda 116 (4080 pruebas, protocolo 86-97;
puerta 77 repetida): sentir el hambre con ritmo cobra
vida. Base107 entrenada y evaluada apagada reproduce la
107 cifra a cifra (88,3 %, aptitud 13,72, valor200
-9,68, nivel 4 96,60, bytes 3005/3008). El candidato
(apartamiento medio sentida-corporal 0,0174 en bayas)
sobrevive 65,0 % (puerta 90 %), come 40,60 con 34,40
dolores, aptitud 4,30 sobre el gradiente solo (-4,77);
herencia no pasa (valor200 -9,57 frente a -6,12 del
fresh con la misma pieza; dolores200 10,25 frente a
8,07; comidas200 10,93 frente a 10,02). Pieza_apagada,
los bytes del candidato evaluados apagados, sobrevive
68,3 % con aptitud 9,33: el cobro viene sobre todo del
mapa entrenado sintiendo con ritmo, y encenderla en el
heredero tambien cobra. Sin clase 56,7 % y -43,38,
clase revuelta 76,7 % y -28,28: la identidad sigue
siendo la causa. El invertido deja de cruzar (81,7 %,
aptitud -3,13). Nivel 4 96,10 (puerta 100), nivel 5
94,62, aptitud 4+5 285,98 frente a 285,29 de base107:
en niveles ayuda un poco. La 77 entera (0,934, azar
3,381, bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Veredicto negativo: supervivencia,
herencia, nivel 4 e invertido no cruzan; bytes y la 77
si. El pico instantaneo era informacion, no ruido: la
rebaja que llega tarde deja al heredero evitando.
Siguiente: el ritmo solo en el heredero sobre el
almacen de la 107, o salir del hambre a otro frente.
"""

from __future__ import annotations

from engine.nano_relation_organism import (
    RelationFitnessStoreOrganism,
    RelationIdentityStoreOrganism)


class HungerRhythmMixin:
    """La rebaja y el empuje leen el hambre sentida."""

    def __init__(self, *args, hunger_rhythm: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.hunger_rhythm = hunger_rhythm
        self.felt_hunger = self.hunger
        self._felt_gap_sum = 0.0
        self._felt_gap_n = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   hunger_rhythm: bool = True, **kwargs):
        """Un recien nacido con su propio ritmo de hambre."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            hunger_rhythm=hunger_rhythm, **kwargs)

    @property
    def mean_felt_gap(self):
        """Cuanto se aparta lo sentido de lo corporal."""
        if not self._felt_gap_n:
            return None
        return self._felt_gap_sum / self._felt_gap_n

    def act(self, sense: tuple) -> int:
        self._felt_gap_sum += abs(self.felt_hunger - self.hunger)
        self._felt_gap_n += 1
        return super().act(sense)

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool,
                      approach: int = 0) -> None:
        super().live_one_step(sense, action, ate, hurt,
                              approach)
        if self.hunger_rhythm:
            self.felt_hunger = (self.felt_hunger
                                + self.hunger) / 2.0
        else:
            self.felt_hunger = self.hunger

    def effective_pain_price(self) -> float:
        """Precio del dolor segun el hambre sentida."""
        if not self.hunger_rhythm:
            return super().effective_pain_price()
        if not self.pain_discount:
            return self.pain_value
        return self.pain_value * (1.0 - self.felt_hunger)

    def _hunger_bonus(self, action: int, sense: tuple) -> float:
        """El empuje a moverse, con el hambre sentida."""
        if not self.hunger_rhythm:
            return super()._hunger_bonus(action, sense)
        if self.hunger_mode == "move" and action != 0:
            return self.felt_hunger * 0.3
        if self.hunger_mode == "smell" and sense[0] != 0 \
                and action == sense[0]:
            return self.felt_hunger * 0.1
        return 0.0

    def waiting_price(self) -> float:
        """Cuanto cuesta quedarse quieto, hambre sentida."""
        if not self.hunger_rhythm:
            return super().waiting_price()
        return self.felt_hunger * 0.3 \
            if self.waiting_cost else 0.0


class HungerRhythmIdentityStoreOrganism(
        HungerRhythmMixin, RelationIdentityStoreOrganism):
    """Bayas 107 con el hambre sentida a ritmo de medias."""


class HungerRhythmFitnessStoreOrganism(
        HungerRhythmMixin, RelationFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

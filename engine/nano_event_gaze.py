"""Refrescar la mirada al comer o doler (ronda 124).

Una frase: el mundo cambia al comer o doler, y la mirada
imaginada no espera al ritmo para enterarse.

La 91 dejo la mirada imaginada recalculandose al nacer y
cada 50 latidos, el ritmo con que se escriben las reglas
desde la 78, asi que la tabla puede ir hasta 49 latidos
por detras del almacen, que aprende en cada latido. El
latido en que come o duele es justo cuando el mundo
cambia (la baya renace en otro sitio) y cuando el mapa
acaba de recibir su leccion mas clara. Consolidar las
reglas en ese latido se probo en la 122-123 y no compro
vida; refrescar la mirada es otra cosa: no toca el
almacen ni sus reglas, solo cuando se vuelve a imaginar
desde el.

La pieza, sobre el organismo de la 107 sin tocar clases
anteriores, cambia una sola cosa: tras cada latido en
que come o duele, la tabla imaginada se invalida y se
recalcula desde el almacen en la siguiente decision,
ademas del ritmo de cada 50 latidos que no se mueve.
Precio entero y descuento 0,9 de la 91 sin mover. Actua
toda la vida, entrenamiento y evaluacion; refrescos por
evento contados como dosis, estado vivo no serializado.
Sin constantes nuevas. Parametro event_gaze: True
candidato, False es la 107 tal cual.

Medido en la ronda 124 (4020 pruebas, protocolo 86-97;
puerta 77 repetida): refrescar la mirada cobra vida.
Base107 apagada reproduce la 107 cifra a cifra (88,3 %,
aptitud 13,72, valor200 -9,68, nivel 4 96,60, bytes
3005/3008). El candidato (78,27 refrescos por evento en
bayas) sobrevive 73,3 % (puerta 90 %), come 42,87 con
35,40 dolores, aptitud 8,73 sobre el gradiente solo
(-4,77); herencia no pasa (valor200 -9,92 frente a
-6,37 del fresh con la pieza; dolores200 10,73 frente a
7,92; comidas200 11,55 frente a 9,47). Pieza_apagada,
los bytes del candidato evaluados apagados, sobrevive
76,7 % con aptitud 10,88: el cobro viene del mapa
entrenado refrescando y tambien de refrescar al
evaluar. Sin clase 55,0 % y -45,88, clase revuelta
71,7 % y -26,70: la identidad sigue siendo la causa.
El invertido cruza entero justo en la puerta (90,0 %,
aptitud 2,45). Nivel 4 96,70 (puerta 100; nivel 5
95,05, dolores 1,67/0,98; niveles 4+5 aptitud 286,45
frente a 285,29 de base107: en niveles ayuda un poco).
Bytes entrenados 3006/3008 y la 77 entera (0,934, azar
3,381, bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Veredicto negativo bajo la puerta
pre-declarada: supervivencia, herencia y nivel 4 no
cruzan; bytes, invertido y la 77 si. Imaginar con el
mapa recien tocado por el evento cobra: la tabla de
hace unos latidos, mas suave, guiaba mejor que la
recien recalculada tras la leccion. Siguiente: la
pieza solo en el heredero sobre el almacen de la 107,
o salir a otro frente.
"""

from __future__ import annotations

from engine.nano_relation_organism import (
    RelationFitnessStoreOrganism,
    RelationIdentityStoreOrganism)


class EventGazeMixin:
    """Invalida la tabla imaginada al comer o doler."""

    def __init__(self, *args, event_gaze: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.event_gaze = event_gaze
        self.event_gaze_refreshes = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   event_gaze: bool = True, **kwargs):
        """Un recien nacido que hereda almacen y duda."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            event_gaze=event_gaze, **kwargs)

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool,
                      approach: int = 0) -> None:
        super().live_one_step(sense, action, ate, hurt,
                              approach)
        if self.event_gaze and (ate or hurt):
            # la siguiente decision imagina desde el mapa
            # ya actualizado con la leccion del evento
            self._imagined_values = None
            self._imagined_transitions = None
            self._imagined_at_step = None
            self.event_gaze_refreshes += 1


class EventGazeIdentityStoreOrganism(
        EventGazeMixin, RelationIdentityStoreOrganism):
    """Bayas 107 refrescando la mirada al comer o doler."""


class EventGazeFitnessStoreOrganism(
        EventGazeMixin, RelationFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

"""El dolor vale en la accion lo que vale en la aptitud (ronda 85).

Una frase: al elegir, dolerse cuesta el doble que comer, como
cuesta al valorar una vida.

La 84 dejo positivo el almacen que hereda, con un limite
declarado: el gradiente solo sigue ganando en valor completo
(aptitud 294,2, cero dolores, frente a 287,0 del candidato); el
almacen aporta comidas, no aptitud. El diagnostico es una
incoherencia de escalas en la casa: la aptitud de la ronda 68
valora una vida como comidas - 2*dolores + 50 si sobrevive,
pero el organismo almacen elige accion desde la 78 con el
resultado anunciado comer 1, doler -1. Al decidir, el dolor le
cuesta la mitad de lo que le cuesta al ser valorado, y compra
2,9 comidas con 5,08 dolores: mal negocio en la escala de la
aptitud.

Esta pieza, sobre el InheritedDirectionStoreOrganism de la 84
sin tocar clases 65-84, cambia una sola cosa: en el valor
anunciado de cada accion doler vale -2, sin constantes nuevas,
el 2 ya es el precio del dolor en la casa. Todo lo demas es la
84: sorpresa de direccion, peso del gradiente segun la duda,
almacen de la 77 y byte de duda heredado. El precio del dolor
es parametro del organismo y no se serializa: es como valora,
no lo que sabe. La atribucion de huida dura (huye siempre del
peligro sentido, como el gradiente solo) separa valorar el
dolor de obedecer la huida.

Medido en la ronda 85 (2880 pruebas, protocolo de la 84 con
dolor1/candidato/dolor3/huida dura compartiendo entrenamiento y
bytes, entrenado85 aparte, fresh y gradiente solo; protocolo de
la 77 repetido): el precio compra aptitud pero no cruza. El
candidato duele 2,31 veces en niveles 4+5 frente a 5,08 de
dolor1, come 193,27 frente a 197,13 y su aptitud sube de 286,96
a 288,63; dolor3 llega a 289,06 y la huida dura a 288,35 con
0,40 dolores, ninguno alcanza al gradiente solo (294,21, cero
dolores, 194,21 comidas). Nivel 4 queda en 97,65 comidas
(puerta 100, aunque por encima del gradiente, 96,73) y nivel 5
en 95,62 con 1,38 dolores. No pierde la puerta de la 77
(estructurada 1,024, azar 3,381, bytes 1408, edicion 100 %,
vueltas 0,442/0,181), bytes entrenados 3202, herencia completa
valor200 36,83 frente a 27,62 del fresh con comidas200 0,914x y
dolores200 0,57 frente a 6,97, y distingue mundos (sorpresa
0,185 frente a 0,269). Veredicto parcial bajo la puerta
pre-declarada: valorar el dolor a su precio de aptitud cura la
mitad de los dolores pagando comidas, pero en estos mundos el
gradiente solo ya es casi optimo en aptitud y el almacen no le
gana; su aporte sigue siendo comidas donde el olor dice la
verdad y herencia que duele poco. Siguiente pieza que pide:
mundos donde el gradiente solo no baste (peligro con identidad,
epocas, rutas) y el almacen deba aportar aptitud, no solo
comidas.
"""

from __future__ import annotations

from engine.nano_inheritance import InheritedDirectionStoreOrganism
from engine.nano_organism import OUTCOME_VALUE
from engine.nano_pruned import PrunedRelearnNanoStore
from engine.nano_trust import MAGIC


class FitnessStoreOrganism(InheritedDirectionStoreOrganism):
    """Direccion 84 que valora el dolor como la aptitud: -2."""

    def __init__(self, seed: int = 0, epsilon: float = 0.1,
                 store: PrunedRelearnNanoStore | None = None,
                 learn: bool = True, pain_value: float = 2.0,
                 hard_flee: bool = False):
        super().__init__(seed=seed, epsilon=epsilon, store=store,
                         learn=learn)
        self.pain_value = pain_value
        self.hard_flee = hard_flee

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   pain_value: float = 2.0, hard_flee: bool = False):
        """Un recien nacido que hereda almacen, duda y precio."""
        assert data[:4] == MAGIC, "no es un organismo con confianza"
        assert len(data) > 8, "faltan los bytes de la herencia"
        org = cls(seed=seed, epsilon=epsilon, learn=learn,
                  pain_value=pain_value, hard_flee=hard_flee,
                  store=PrunedRelearnNanoStore.from_bytes(data[7:-1]))
        org.surprise = data[-1] / 255.0
        return org

    def _action_value(self, action: int) -> float:
        """Valor anunciado con el dolor a su precio de aptitud."""
        context = tuple(self.store.history[-2:]
                        + [self.action_base + action + 1])
        dist = self.store.predict(context)
        values = (OUTCOME_VALUE[0], -self.pain_value) \
            + OUTCOME_VALUE[2:]
        return sum(dist[self.outcome_base + i] * value
                   for i, value in enumerate(values))

    def act(self, sense: tuple) -> int:
        if self.hard_flee and sense[2] != 0 \
                and self._rng.random() >= self.epsilon:
            # atribucion: huir siempre, como el gradiente solo
            self._see(self._sense_symbol(sense))
            return -sense[2]
        return super().act(sense)

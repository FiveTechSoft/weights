"""La mirada nace cautelosa hasta que el mundo la confirma (ronda 92).

Una frase: el recien nacido hereda el almacen, pero no la
confianza en imaginar desde el; esa la gana viviendo.

La 91 dejo medido que imaginar el rodeo desde el almacen
compra vida y aptitud en bayas (supervivencia 81,7 %,
aptitud 13,95; invertido cruza por primera vez, 95 % y
6,43), pero el heredero se duele pronto (herencia valor200
-8,57 frente a -5,12 del fresh; dolores200 9,60 frente a
7,67), nivel 4 queda en 96,85 comidas y bytes 5421. La
pieza que pidio: que la mirada nazca cautelosa hasta que el
mundo la confirme, o podar el alfabeto de latidos como en
la 79 sin perder la clase. Se elige la primera: ataca el
dolor temprano del heredero, no los bytes.

La pieza, sobre el organismo de la 91 sin tocar clases
65-91, conserva entero lo de la 91 y cambia una sola cosa:
lo imaginado pesa segun una confianza en la mirada. La
confianza nace en el suelo de la confianza del olor de la
79, 1/16, y multiplica el futuro imaginado al elegir:
recien nacido manda el almacen casi entero y la mirada
apenas desempata. No se hereda la confianza, se hereda el
almacen, declarado: cada vida la mirada vuelve a nacer
cautelosa. Confirmacion sin constantes nuevas: al actuar se
guarda la fila imaginada del siguiente lo sentido para la
accion hecha, la transicion que la propia mirada uso;
cuando llega el siguiente lo sentido, si la fila le daba al
menos la probabilidad uniforme el mundo confirma y la
confianza se duplica hasta 1, y si le daba menos se parte
por la mitad con suelo 1/16. Es la regla de la 79 aplicada
a la mirada; cuatro confirmaciones seguidas la llevan del
suelo a entera. Si la accion fue al azar no hubo mirada que
confirmar y no se actualiza. Confianza y fila pendiente son
estado vivo y no se serializan; los bytes son los de la
86-91. Con gaze_caution apagado la confianza vale 1 siempre
y el organismo es la 91 tal cual, para atribuciones.

Atribuciones declaradas: base91 (la 91, entrena aparte),
cautelosa_solo_eval (bytes base91 con cautela), sin_cautela
(bytes del candidato sin cautela) y sin_clase (la misma
pieza sin guardar la clase).

Medido en la ronda 92 (4080 pruebas, protocolo de la
86-91 sin ablandar el mundo; protocolo de la 77 repetido):
la cautela en esta forma no compra, porque el mundo la
confirma demasiado facil. La confianza media del candidato
en bayas es 0,986: la fila imaginada casi siempre da al
siguiente lo sentido al menos la probabilidad uniforme, asi
que la mirada nace cautelosa unos latidos y enseguida manda
entera, justo cuando el heredero se duele. En bayas el
candidato sobrevive 81,7 % (puerta 90 %, igual que base91
reproducida de la 91), come 45,27 con 38,08 dolores y
aptitud 9,93, por encima del gradiente solo (-4,77), de
sin_clase (-41,80, 65,33 dolores) y de clase_revuelta
(-34,63), pero por debajo de base91 (13,95) y de
cautelosa_solo_eval (85 %, aptitud 14,27, el mejor brazo
heredero: nacer cauteloso sobre el almacen de la 91 si
compra algo, entrenar cauteloso lo cobra). Herencia
completa no pasa y empeora (valor200 -9,78 frente a -5,27
del fresh, que gana en aptitud entera con 18,48;
dolores200 10,30 frente a 7,72). El invertido cruza justo
(supervivencia 90 %, aptitud 1,70 sobre el gradiente).
Nivel 4 queda en 96,70 comidas (puerta 100; nivel 5:
94,90, dolores 1,88/1,70, supervivencia 100 % en ambos) y
bytes entrenados 5416 (puerta 4096). No pierde la puerta
de la 77 (estructurada 1,024, azar 3,381, bytes 1408,
edicion 100 % y 0 dano, vueltas 0,442/0,181). Veredicto
negativo bajo la puerta pre-declarada: confirmar contra el
uniforme es confirmar casi siempre; la cautela que pide el
heredero tendria que durar hasta que la mirada acierte
donde duele, no donde el mundo es predecible, o podar el
alfabeto de latidos como en la 79 sin perder la clase.
"""

from __future__ import annotations

from engine.nano_lookahead import (LookaheadFitnessStoreOrganism,
                                   LookaheadIdentityStoreOrganism)

# el suelo de la confianza del olor de la 79: ahi nace la mirada
GAZE_FLOOR = 1 / 16


class CautiousGazeMixin:
    """Lo imaginado pesa segun la confianza que el mundo confirma."""

    def __init__(self, *args, gaze_caution: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.gaze_caution = gaze_caution
        self.gaze_trust = GAZE_FLOOR if gaze_caution else 1.0
        self._pending_row = None
        self._gaze_rows = {}
        self._gaze_rows_step = None
        self._trust_sum = 0.0
        self._trust_n = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   gaze_caution: bool = True, **kwargs):
        """Un recien nacido: hereda almacen, no confianza."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            gaze_caution=gaze_caution, **kwargs)

    @property
    def mean_gaze_trust(self) -> float:
        """Confianza media de la mirada en esta vida."""
        if self._trust_n == 0:
            return self.gaze_trust
        return self._trust_sum / self._trust_n

    def imagined_future(self, sense: int, action: int) -> float:
        future = super().imagined_future(sense, action)
        if self._imagined_transitions is not None:
            if self._gaze_rows_step != self.steps:
                self._gaze_rows = {}
                self._gaze_rows_step = self.steps
            self._gaze_rows[action] = \
                self._imagined_transitions[sense, action]
        return self.gaze_trust * future

    def act(self, sense: tuple) -> int:
        if self.gaze_caution and self._pending_row is not None:
            symbol = self._sense_symbol(sense)
            row = self._pending_row
            self._pending_row = None
            if symbol < len(row) and \
                    row[symbol] >= 1.0 / len(row):
                # el mundo confirma lo imaginado: confiar mas
                self.gaze_trust = min(1.0, self.gaze_trust * 2)
            else:
                # lo imaginado no vio venir esto: confiar menos
                self.gaze_trust = max(GAZE_FLOOR,
                                      self.gaze_trust / 2)
        self._trust_sum += self.gaze_trust
        self._trust_n += 1
        return super().act(sense)

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool,
                      approach: int = 0) -> None:
        # la fila que la mirada uso para la accion hecha, si la
        # hubo este latido (con epsilon no hubo mirada)
        if self._gaze_rows_step == self.steps:
            self._pending_row = self._gaze_rows.get(action)
        else:
            self._pending_row = None
        self._gaze_rows = {}
        self._gaze_rows_step = None
        super().live_one_step(sense, action, ate, hurt, approach)


class CautiousIdentityStoreOrganism(
        CautiousGazeMixin, LookaheadIdentityStoreOrganism):
    """Identidad 86 con mirada 91 que nace cautelosa."""


class CautiousFitnessStoreOrganism(
        CautiousGazeMixin, LookaheadFitnessStoreOrganism):
    """La misma cautela sin clase: atribucion sin_clase."""

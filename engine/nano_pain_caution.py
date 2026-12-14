"""La cautela dura hasta acertar donde duele (ronda 93).

Una frase: la confianza en la mirada solo se gana o se
pierde cuando duele; acertar lo predecible no da confianza.

La 92 dejo medido que confirmar la mirada contra el uniforme
confirma casi siempre (confianza media 0,986 en bayas): la
mirada nace cautelosa unos latidos y enseguida manda entera,
justo cuando el heredero se duele (herencia valor200 -9,78
frente a -5,27 del fresh; dolores200 10,30 frente a 7,72),
nivel 4 en 96,70 comidas y bytes 5416. La pieza que pidio:
que la cautela dure hasta que la mirada acierte donde
duele, no donde el mundo es predecible, o podar el alfabeto
de latidos como en la 79 sin perder la clase. Se elige la
primera: ataca el dolor temprano del heredero, no los bytes.

La pieza, sobre el organismo de la 91 sin tocar clases
65-92, conserva entero lo de la 91 y cambia una sola cosa
respecto a la 92: cuando se mueve la confianza en la
mirada. La confianza nace en el suelo de la 79, 1/16, y
multiplica el futuro imaginado al elegir; no se hereda la
confianza, se hereda el almacen, declarado. Pero solo se
actualiza cuando el latido duele: al doler se lee lo que el
almacen anunciaba para la accion hecha (distribucion de
resultados renormalizada sobre los 5 resultados, como
imagina la 91, leida antes de ver accion y resultado); si
anunciaba doler con al menos la probabilidad uniforme entre
resultados (1/5), la mirada acerto donde duele y la
confianza se duplica hasta 1; si anunciaba menos, el dolor
la cogio por sorpresa y se parte por la mitad con suelo
1/16. Es la regla de la 79/92, pero el examen solo ocurre
donde duele: acertar lo predecible no da confianza, y
evitar el dolor tampoco la da (si nunca duele, la mirada
sigue cautelosa, declarado: la cautela es el estado
seguro). El dolor ensena venga la accion de donde venga,
tambien epsilon, declarado. Confianza y conteos de examen
son estado vivo y no se serializan; los bytes son los de la
86-92. Con pain_caution apagado la confianza vale 1 siempre
y el organismo es la 91 tal cual, para atribuciones.

Atribuciones declaradas: base92 (la 92, entrena aparte),
dolor_solo_eval (bytes base92 con cautela de dolor),
sin_cautela (bytes del candidato sin cautela) y sin_clase
(la misma pieza sin guardar la clase).

Medido en la ronda 93 (4080 pruebas, protocolo de la
86-92 sin ablandar el mundo; protocolo de la 77 repetido):
la cautela dura mas, pero no compra la puerta. La confianza
media del candidato en bayas es 0,730 frente a 0,986 de
base92 reproducida de la 92, con 40,5 examenes de dolor y
33,1 acertados: donde duele tambien acierta casi siempre
(82 %), porque moverse hacia la venenosa sabiendolo anuncia
doler de sobra. En bayas el candidato sobrevive 81,7 %
(puerta 90 %, igual que base92), come 49,37 con 40,50
dolores y aptitud 9,20, sobre el gradiente solo (-4,77),
sin_clase (-40,52, 63,17 dolores, confianza clavada en el
suelo: sin clase nunca ve venir el dolor) y clase_revuelta
(-36,70), pero bajo base92 (9,93) y con dolor_solo_eval
peor (73,3 %, aptitud 7,65); sin_cautela desde los mismos
bytes sobrevive 83,3 % con aptitud 6,92. Herencia completa
no pasa (valor200 -8,77 frente a -4,98 del fresh, que gana
en aptitud entera con 26,15; dolores200 9,68 frente a
6,95), aunque mejora la de base92 (-9,78). El invertido ya
no cruza (supervivencia 68,3 %, aptitud -2,98; en la 92,
90 % y 1,70). Nivel 4 en 96,42 comidas (puerta 100; nivel
5: 95,85, dolores 1,85/1,57, supervivencia 100 % en ambos)
y bytes entrenados 5377 (puerta 4096). No pierde la puerta
de la 77 (estructurada 1,024, azar 3,381, bytes 1408,
edicion 100 % y 0 dano, vueltas 0,442/0,181). Veredicto
negativo bajo la puerta pre-declarada: examinar solo donde
duele alarga la cautela sin convertirla en vida ni en
herencia; queda la otra via, podar el alfabeto de latidos
como en la 79 sin perder la clase.
"""

from __future__ import annotations

from engine.nano_cautious import GAZE_FLOOR
from engine.nano_lookahead import (LookaheadFitnessStoreOrganism,
                                   LookaheadIdentityStoreOrganism)
from engine.nano_organism import OUTCOME_VALUE

# el uniforme entre los 5 resultados: anunciar doler al
# menos eso es haberlo visto venir
PAIN_UNIFORM = 1.0 / len(OUTCOME_VALUE)


class PainCautionMixin:
    """Lo imaginado pesa segun acertar donde duele."""

    def __init__(self, *args, pain_caution: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.pain_caution = pain_caution
        self.gaze_trust = GAZE_FLOOR if pain_caution else 1.0
        self.pain_exams = 0
        self.pain_exams_right = 0
        self._trust_sum = 0.0
        self._trust_n = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   pain_caution: bool = True, **kwargs):
        """Un recien nacido: hereda almacen, no confianza."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            pain_caution=pain_caution, **kwargs)

    @property
    def mean_gaze_trust(self) -> float:
        """Confianza media de la mirada en esta vida."""
        if self._trust_n == 0:
            return self.gaze_trust
        return self._trust_sum / self._trust_n

    def imagined_future(self, sense: int, action: int) -> float:
        return self.gaze_trust * super().imagined_future(
            sense, action)

    def announced_pain(self, action: int) -> float:
        """Doler anunciado para esta accion, renormalizado.

        La historia aun termina en lo sentido de este latido:
        contexto como el valor de un paso, distribucion de
        resultados renormalizada como imagina la 91.
        """
        context = tuple(self.store.history[-2:]
                        + [self.action_base + action + 1])
        dist = self.store.predict(context)
        part = dist[self.outcome_base:
                    self.outcome_base + len(OUTCOME_VALUE)]
        total = sum(part)
        if total <= 0:
            return PAIN_UNIFORM
        return part[1] / total

    def act(self, sense: tuple) -> int:
        self._trust_sum += self.gaze_trust
        self._trust_n += 1
        return super().act(sense)

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool,
                      approach: int = 0) -> None:
        if self.pain_caution and hurt and self.store.history:
            # el examen solo ocurre donde duele, y se lee lo
            # anunciado antes de ver accion y resultado
            self.pain_exams += 1
            if self.announced_pain(action) >= PAIN_UNIFORM:
                # la mirada vio venir el dolor: confiar mas
                self.pain_exams_right += 1
                self.gaze_trust = min(1.0, self.gaze_trust * 2)
            else:
                # el dolor la cogio por sorpresa: confiar menos
                self.gaze_trust = max(GAZE_FLOOR,
                                      self.gaze_trust / 2)
        super().live_one_step(sense, action, ate, hurt, approach)


class PainCautionIdentityStoreOrganism(
        PainCautionMixin, LookaheadIdentityStoreOrganism):
    """Identidad 86 con mirada cautelosa hasta acertar."""


class PainCautionFitnessStoreOrganism(
        PainCautionMixin, LookaheadFitnessStoreOrganism):
    """La misma cautela sin clase: atribucion sin_clase."""

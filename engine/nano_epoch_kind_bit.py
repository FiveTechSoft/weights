"""El conteo propio se reinicia al contradecirse (ronda 131).

Una frase: cuando un desenlace decisivo contradice el
signo que el propio conteo anuncia, la epoca anterior ya
no manda; el conteo de esa clase empieza de nuevo con
ese desenlace.

La 130 conto el bit solo con desenlaces propios desde el
nacimiento y compro casi toda la puerta: supervivencia
95,0 % (puerta 90 %), 113,38 comidas, 1,07 dolores,
aptitud 158,75, nivel 4 112,15 (puerta 100), invertido
100 %, bytes 3005/3008 y la 77 entera. La herencia casi
entera: valor200 20,02 frente a 17,68 del fresh y
comidas200 22,08 frente a 19,68 pasan, pero dolores200
1,033 frente a 1,000 del fresh no pasa la guarda, por
0,033 (dos dolores en 60 semillas). El alias sigue
cobrando al contar en entrenamiento mezclado: share
propio al cerrar share0 1,0 y share1 media +0,199,
signos correctos 0/60, con 279,82 y 444,38 desenlaces
decisivos propios por clase; entrenar con el bit propio
duele mas (188,13 dolores frente a 103,37 base129) y
nivel 5 sigue caido (39,20 comidas frente a 94,28
base107), donde contar "cerca" como clase sigue mandando
al elegir.

La pieza, sobre la 130 sin tocar clases anteriores, sin
op nuevo y sin constantes nuevas, es la segunda salida
que la propia 130 pidio, en su forma sentida mas simple:
nadie le dice al organismo que el mundo cambio; lo
siente cuando un desenlace decisivo contradice el signo
que su propio conteo anuncia. Organismo de la 130 entero
y una sola cosa cambia al anotar: si el desenlace
decisivo propio de una clase (comio o dolio al moverse
hacia lo sentido sin peligro y con direccion no nula,
como la 130) contradice el signo actual de share de esa
clase (share > 0 y dolio, o share < 0 y comio), el
conteo propio de esa clase se reinicia a solo ese
desenlace ([1, 0] si comio, [0, 1] si dolio) en vez de
sumarse a la epoca anterior; si confirma el signo o
share es 0, se suma como la 130. Reinicios contados como
dosis, por clase. Todo lo demas es la 130: share por
clase de los conteos propios, 0,3*share hacia lo sentido
y resta alejandose al elegir, heredero nace con conteos
a cero y no reconstruye el bit de las filas heredadas,
sin clase (keep_kind False) inerte, congelado (learn
False) no anota ni reinicia, conteos y reinicios estado
vivo no serializado, sin bytes nuevos. Actua toda la
vida, entrenamiento y evaluacion. Parametro
epoch_kind_bit: True candidato, False es la 130 tal
cual; own_kind_bit=False sigue siendo la 129 y
kind_bit=False la 107. Riesgo declarado antes de medir:
en un mundo probabilistico un solo desenlace
minoritario reinicia la epoca entera; en bayas el
desenlace decisivo por clase es determinista, asi que la
contradiccion solo puede venir de que el significado del
segundo hueco cambio o de clase revuelta.

Medido en la ronda 131 (4560 pruebas, protocolo 86-97;
puerta 77 repetida): reiniciar la epoca limpia el
entrenamiento y compra la supervivencia entera, pero la
guarda de dolores200 se aleja. Base130 apagada reproduce
la 130 cifra a cifra (95,0 %, aptitud 158,75, valor200
20,02, dolores200 1,033, nivel 4 112,15, bytes
3005/3008) y base107 la 107 (88,3 %, 13,72, -9,68,
96,60, 3005/3008). El candidato (1000,00 aplicaciones en
bayas, 2,10 reinicios de la clase 1 y 0,00 de la 0 al
entrenar) sobrevive 100 % (puerta 90 %), come 119,62 con
1,28 dolores y aptitud 167,05 sobre el gradiente solo
(-4,77) y sobre el fresh con la pieza (86,7 %, 102,57,
1,02, 143,87, identico a la 130 como se declaro: en
bayas sus desenlaces nunca se contradicen);
pieza_apagada desde sus bytes cae a 80,0 % y 1,20, con
dolores200 15,88: la regla es causa de la vida comprada
y el almacen entrenado evitando apenas avisa sin ella.
Nivel 4 cruza entero: 113,12 comidas (puerta 100), 0,67
dolores, supervivencia 100 %. Invertido cruza entero e
identico a la 130 (100 %, 119,57, 1,08, 167,40): con la
clase 0 venenosa ningun desenlace contradice el signo y
nunca reinicia. Bytes 2983/3008 y la 77 entera (0,934,
azar 3,381, bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Sin clase 56,7 % y -40,33; clase revuelta
0,0 % y -2,13, come 1,83: el riesgo declarado se cumple
ahi, cada contradiccion reinicia y el bit persigue el
ultimo desenlace al azar. Herencia: valor200 20,95
frente a 17,68 y comidas200 23,38 frente a 19,68 pasan,
pero dolores200 1,217 frente a 1,000 no pasa la guarda,
peor que la 130 (1,033). El alias al contar queda
resuelto en el entrenamiento: share por fase [0, +1]
tras nivel 2, [+1, -1] tras bayas con signos 60/60,
[+1, +0,10] tras nivel 3 y [+1, -1] tras bayas, nivel 4
y nivel 5; entrenar duele 14,10 frente a 188,13 de la
130, aunque muere mas (3,73 muertes frente a 1,40) y
come menos (541,00 frente a 592,67). Nivel 5 sigue
caido (38,50 comidas frente a 94,28 base107,
supervivencia 98,3 %, aptitud 4+5 246,41 frente a
285,29). Veredicto negativo bajo la puerta
pre-declarada: solo la guarda de dolores200 no cruza;
supervivencia, valor200, comidas200, nivel 4, bytes,
invertido y la 77 si. Lo que el padre evita viviendo,
el heredero lo paga en sus primeros 200 latidos: el
almacen limpio avisa menos. Siguiente pieza que pide:
que el bit de la epoca viaje en los bytes para que el
heredero nazca sabiendo, o separar el significado por
mundo sentido conservando el aviso en el almacen.
"""

from __future__ import annotations

from engine.nano_own_kind_bit import (
    OwnKindBitFitnessStoreOrganism,
    OwnKindBitIdentityStoreOrganism,
    OwnKindBitMixin)


class EpochKindBitMixin:
    """La contradiccion decisiva reinicia la epoca del bit."""

    def __init__(self, *args, epoch_kind_bit: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.epoch_kind_bit = epoch_kind_bit
        # reinicios de epoca por clase sentida, dosis viva
        self.epoch_resets = [0, 0]

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   epoch_kind_bit: bool = True, **kwargs):
        """Un recien nacido: almacen heredado, bit a cero."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            epoch_kind_bit=epoch_kind_bit, **kwargs)

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool,
                      approach: int = 0) -> None:
        if self.epoch_kind_bit and self.own_kind_bit \
                and self.kind_bit and self.keep_kind \
                and self.learn and sense[2] == 0 \
                and sense[0] != 0 and action == sense[0] \
                and (ate or hurt):
            kind = 1 if sense[1] else 0
            eat, pain = self.own_kind_counts[kind]
            # el signo anunciado contradicho por lo vivido:
            # la epoca anterior era de otro significado
            if (ate and pain > eat) or (hurt and eat > pain):
                self.own_kind_counts[kind] = \
                    [1, 0] if ate else [0, 1]
                self.epoch_resets[kind] += 1
                # anotado ya: que la 130 no lo sume otra vez
                super(OwnKindBitMixin, self).live_one_step(
                          sense, action, ate, hurt, approach)
                return
        super().live_one_step(sense, action, ate, hurt,
                              approach)


class EpochKindBitIdentityStoreOrganism(
        EpochKindBitMixin, OwnKindBitIdentityStoreOrganism):
    """Bayas 130 con el conteo propio por epocas."""


class EpochKindBitFitnessStoreOrganism(
        EpochKindBitMixin, OwnKindBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

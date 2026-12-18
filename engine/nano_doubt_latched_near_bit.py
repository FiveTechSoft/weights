"""El cerrojo de duda calla el bit de "cerca" (ronda 136).

Una frase: donde la duda cruza su cota el bit calla del
todo el resto de la vida, y donde no, manda entero.

Puerta de bayas entera desde la 132. La 133 silencio el
bit al sentirse peligro (nivel 5 curado 94,08, nivel 4
cayo 98,58). La 134 puso dos conteos por mundo sentido
(nivel 4 curado 113,82, nivel 5 cayo 37,85). La 135
rebajo el bit de "cerca" en proporcion a la duda de
direccion de la 83: bayas 100 % aptitud 170,10,
herencia entera, nivel 4 cruza 107,22, invertido 100 %,
nivel 5 se recupera de 37,85 a 79,68 pero no cruza la
puerta 90. La duda distingue los niveles (confianza
media 0,655 nivel 4 frente a 0,218 nivel 5) pero
rebajar en proporcion deja demasiado bit donde el olor
miente; las rachas de confianza siguen empujando.
Veredicto negativo. La propia 135 pidio que la duda
calle del todo al cruzar su cota. Subir el mundo
componiendo lado y clase en el anillo es letal por
geometria (humo de la 133); no se repite.

La pieza, sobre la 135 sin tocar clases anteriores,
sin op nuevo, sin constantes nuevas y sin bytes
nuevos, es la primera salida que la propia 135 pidio:
el bit de "cerca" manda entero como la 134 mientras la
sorpresa de direccion sostenida no cruce la cota alta
de la 82 (0,3, donde el peso del gradiente ya es
maximo y la confianza de la 135 llega a 0), y en cuanto
la cruza tras el cerrojo de peligro, el cerrojo de
duda cierra y el bit calla del todo el resto de esta
vida, como la 133. Las rachas de confianza ya no
pueden reabrirlo donde el olor miente. Solo calla el
bit de "cerca"; el de clase en bayas manda entero como
la 134/135. El cerrojo es estado vivo y no viaja: el
heredero nace sin el, pero con la sorpresa del padre
en el byte de duda heredado (84), y si esa sorpresa ya
cruza la cota al sentirse el peligro, cierra en los
primeros latidos. Contar desenlaces no cambia: los dos
conteos cuentan, reinician epoca y viajan en los
mismos bytes; lo que se duda es mandar, no recordar.
Parametro doubt_latched_near_bit: True candidato (la
rebaja proporcional de la 135 queda apagada), False es
la 135 tal cual con bytes identicos;
doubted_near_bit=False sigue siendo la 134,
two_world_bits=False la 133,
danger_silences_bit=False la 132,
epoch_bit_travels=False la 131, epoch_kind_bit=False
la 130, own_kind_bit=False la 129 y kind_bit=False la
107. Sin clase inerte, congelado no cuenta pero el
bonus manda o calla al elegir, fresh nace con sorpresa
0 y los dos conteos a cero, sin cerrojo. Nadie dice
que nivel es cual ni si el olor miente: la duda sale
de lo que la propia vida anuncia y le pasa. Riesgos
declarados antes de medir: el heredero nace con la
sorpresa de la fase 5 (media 0,308 en la 135) y en
nivel 4 el cerrojo puede cerrar antes de que baje,
volviendo hacia la 133; una racha de sorpresa sobre
0,3 en nivel 4 cierra el cerrojo para siempre en esa
vida aunque el olor diga verdad; en entrenamiento si
cierra en la fase 4, la 5 se vive sin bit como la 133
y el almacen que viaja puede diferir de la 135.

Medido en la ronda 136 (4560 pruebas, protocolo 86-97;
puerta 77 repetida): el cerrojo cura el nivel 5 y
cobra el 4 por 0,93 comidas. Base135 apagada reproduce
la 135 cifra a cifra (100 %, aptitud 170,10, valor200
23,47, dolores200 0,150, nivel 4 107,22, nivel 5
79,68, bytes 3010/3016) y base107 la 107 (88,3 %,
13,72, -9,68, 96,60, 94,28, 3009/3012). El candidato
entrena como la 133 (589,82 comidas y 11,93 dolores
frente a 586,22 y 12,15 base135, muertes 3,63 en
ambos): el cerrojo cierra en el latido 4008,98 del
entrenamiento, nada mas sentirse el peligro en la
fase 4 (4005,32), en las 60 semillas, y las fases 4/5
se viven sin bit; conteo de clase limpio ([219,83, 0,
0, 1,98], signos del heredero 60/60) y de "cerca" de
un solo lado ([109,52, 0, 0, 0], share [+1, 0], sin
reinicios). En bayas sobrevive 100 % (puerta 90 %),
come 120,43 con 0,08 dolores y aptitud 170,27, sobre
el fresh con la pieza (86,7 %, 102,57, 1,02, 143,87);
pieza_apagada desde sus bytes cae a 70,0 % y -0,72.
Herencia entera: valor200 23,78 frente a 17,68,
comidas200 23,88 frente a 19,68 y dolores200 0,050
frente a 1,000. Invertido cruza entero (100 %,
120,47, 0,03, 170,40). Bytes 3001/3016 sin bytes
nuevos y la 77 entera (0,934, azar 3,381, bytes 924,
edicion 100 %/0, vueltas 0,458/0,186). Sin clase
56,7 % y -40,33; clase revuelta 0,0 % y -1,00. Nivel
5 se cura entero: 94,23 comidas (puerta 90) frente a
79,68 base135 y 94,28 base107, cerrojo cerrado en las
60 semillas en el latido 12,37, solo 11,07
aplicaciones; aptitud 4+5 286,57 frente a 281,56
base135 y 285,29 base107. Pero nivel 4 cae: 99,07
comidas frente a puerta 100 y 107,22 base135, cerrojo
cerrado tambien en las 60 semillas, en el latido
44,28, con solo 36,62 aplicaciones y sorpresa media
0,162: el riesgo declarado se cumple, nacer con la
duda de la fase 5 y las primeras fluctuaciones cierran
el cerrojo donde el olor dice verdad, y no se reabre.
Veredicto negativo bajo la puerta pre-declarada: solo
el nivel 4 no cruza, por 0,93 comidas; supervivencia,
herencia entera, nivel 5, bytes, invertido y la 77
si. Callar del todo cura donde el olor miente y cobra
donde dice verdad: el cerrojo sin reapertura no
distingue, solo llega antes en el 5 que en el 4.
Siguiente pieza que pide: cerrojo con reapertura en
la cota baja de la 82 (sorpresa <= 0,1 reabre, entre
las dos cotas existentes, sin constantes nuevas), o
contar el bit de "cerca" solo cuando moverse hacia lo
sentido acerca de verdad, la otra salida de la 134.
"""

from __future__ import annotations

from engine.nano_doubted_near_bit import (
    DoubtedNearBitFitnessStoreOrganism,
    DoubtedNearBitIdentityStoreOrganism)


class DoubtLatchedNearBitMixin:
    """El bit de "cerca" manda entero o calla del todo."""

    def __init__(self, *args,
                 doubt_latched_near_bit: bool = True,
                 **kwargs):
        if doubt_latched_near_bit:
            # la rebaja proporcional de la 135 queda
            # apagada: entero o nada
            kwargs["doubted_near_bit"] = False
        super().__init__(*args, **kwargs)
        self.doubt_latched_near_bit = doubt_latched_near_bit
        # cerrojo vivo: no viaja en los bytes, el
        # heredero nace sin el
        self.doubt_latched = False
        self.doubt_latch_step = None

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   doubt_latched_near_bit: bool = True,
                   **kwargs):
        """Un recien nacido: hereda bits y duda, no el cerrojo."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            doubt_latched_near_bit=doubt_latched_near_bit,
            **kwargs)

    def _doubt_latch(self) -> None:
        if self.doubt_latched_near_bit and self.two_world_bits \
                and self.danger_sensed \
                and not self.doubt_latched \
                and self.surprise >= 0.3:
            # la cota alta de la 82: duda entera, el bit
            # calla el resto de esta vida
            self.doubt_latched = True
            self.doubt_latch_step = self.steps

    def act(self, sense: tuple) -> int:
        applied = self.kind_bit_applied
        action = super().act(sense)
        if self.doubt_latched_near_bit and self.two_world_bits \
                and self.danger_sensed and self.doubt_latched:
            # callado por el cerrojo no cuenta como aplicacion
            self.kind_bit_applied = applied
        # dosis: confianza al aplicar, para comparar con
        # la rebaja proporcional de la 135
        if self.doubt_latched_near_bit and self.two_world_bits \
                and self.danger_sensed and self.kind_bit \
                and self.keep_kind and sense[2] == 0 \
                and sense[0] != 0:
            self.near_trust_sum += (
                0.0 if self.doubt_latched else 1.0)
            self.near_trust_n += 1
        return action

    def kind_bit_bonus(self, action: int) -> float:
        self._doubt_latch()
        if self.doubt_latched_near_bit and self.two_world_bits \
                and self.danger_sensed and self.doubt_latched:
            return 0.0
        return super().kind_bit_bonus(action)


class DoubtLatchedNearBitIdentityStoreOrganism(
        DoubtLatchedNearBitMixin,
        DoubtedNearBitIdentityStoreOrganism):
    """Bayas 135 con el bit de "cerca" bajo cerrojo de duda."""


class DoubtLatchedNearBitFitnessStoreOrganism(
        DoubtLatchedNearBitMixin,
        DoubtedNearBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

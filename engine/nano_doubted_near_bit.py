"""La duda de direccion rebaja el bit de "cerca" (ronda 135).

Una frase: donde el olor miente la sorpresa sostenida
rebaja el bit, y donde dice verdad el bit manda entero.

La 132 cruzo la puerta de bayas entera (100 %, aptitud
169,28, herencia entera, nivel 4 107,53, invertido
100 %), nivel 5 caido a 32,08. La 133 silencio el bit
al sentirse peligro: bayas 100 % aptitud 170,27, nivel
5 curado 94,08, nivel 4 cayo a 98,58. La 134 puso dos
conteos por mundo sentido: bayas 100 % aptitud 170,07,
herencia entera, nivel 4 curado 113,82, invertido
100 %, pero nivel 5 cayo a 37,85 porque el bit de
"cerca" aprendido donde el olor dice verdad manda
tambien donde miente. Veredicto negativo. Dos mundos
sentidos no bastan: los niveles 4 y 5 se sienten igual
por el peligro y se distinguen por si el olor dice
verdad. La propia 134 pidio un cerrojo que distinga el
nivel donde el olor miente, sentido por la propia
vida. Subir el mundo componiendo lado y clase en el
anillo es letal por geometria (humo de la 133); no se
repite.

La pieza, sobre la 134 sin tocar clases anteriores,
sin op nuevo, sin constantes nuevas y sin bytes
nuevos, es la primera salida que la propia 134 pidio:
la sorpresa de direccion de la 83, que ya vive en el
organismo y distinguia mundos (0,187 en nivel 4 frente
a 0,271 en nivel 5), rebaja el bit de "cerca". La 82
ya convierte sorpresa en peso del gradiente con cotas
0,1 y 0,3; la confianza es el complemento en esa misma
escala, confianza = (0,3 - peso) / 0,2, en [0, 1]:
sorpresa <= 0,1, confianza 1 y el bit manda entero
como la 134; sorpresa >= 0,3, confianza 0 y el bit
calla como la 133; entre medias manda rebajado en
proporcion. La autoridad que la duda quita al bit es
la misma que la 82/83 da a lo que acaba de pasar.
Solo se rebaja el bit de "cerca", tras el cerrojo de
peligro; el bit de clase en bayas manda entero como la
134, para no cobrar la puerta ya cruzada. Contar
desenlaces no cambia: los dos conteos cuentan,
reinician epoca y viajan en los mismos bytes; lo que
se duda es mandar, no recordar. Parametro
doubted_near_bit: True candidato, False es la 134 tal
cual con bytes identicos; two_world_bits=False sigue
siendo la 133, danger_silences_bit=False la 132,
epoch_bit_travels=False la 131, epoch_kind_bit=False
la 130, own_kind_bit=False la 129 y kind_bit=False la
107. Sin clase inerte, congelado no cuenta pero el
bonus rebajado si manda al elegir, fresh nace con
sorpresa 0 y los dos conteos a cero, el heredero nace
con la sorpresa del padre en el byte de duda heredado
y sin cerrojo, como la 134. Nadie dice que nivel es
cual ni si el olor miente: la duda sale de lo que la
propia vida anuncia y le pasa. Riesgos declarados
antes de medir: la confianza media que dejan las
sorpresas de la 83 (aprox. 0,57 y 0,15) puede no
bastar rebaja en el nivel 5 o cobrar de mas en el 4;
la sorpresa fluctua latido a latido y habra rachas de
confianza donde el olor miente y de duda donde dice
verdad; el heredero nace con la sorpresa de la fase 5
y en nivel 4 puede tardar en confiar; en
entrenamiento la pieza actua en las fases 4/5 y el
almacen que viaja puede diferir de la 134.

Medido en la ronda 135 (4560 pruebas, protocolo 86-97;
puerta 77 repetida): la duda compra el nivel 4 y
recupera buena parte del 5, pero no lo cruza.
Base134 apagada reproduce la 134 cifra a cifra
(100 %, aptitud 170,07, valor200 23,75, dolores200
0,133, nivel 4 113,82, nivel 5 37,85, bytes
2977/3016) y base107 la 107 (88,3 %, 13,72, -9,68,
96,60, 94,28, 3009/3012). El candidato entrena mejor
que base134 (586,22 comidas y 12,15 dolores frente a
556,30 y 12,00, muertes 3,63 en ambos); cerrojo en el
latido 4005, conteo de clase limpio ([219,83, 0, 0,
1,98], signos 60/60) y de "cerca" de un solo lado
([107,28, 0, 0, 0], share [+1, 0], sin reinicios). En
bayas sobrevive 100 % (puerta 90 %), come 120,50 con
0,20 dolores y aptitud 170,10, sobre el fresh con la
pieza (86,7 %, 102,57, 1,02, 143,87); pieza_apagada
desde sus bytes cae a 60,0 % y -2,78. Herencia entera:
valor200 23,47 frente a 17,68, comidas200 23,77
frente a 19,68 y dolores200 0,150 frente a 1,000.
Invertido cruza entero (100 %, 120,47, 0,03, 170,40).
Bytes 3010/3016 sin bytes nuevos y la 77 entera
(0,934, azar 3,381, bytes 924, edicion 100 %/0,
vueltas 0,458/0,186). Sin clase 56,7 % y -40,33;
clase revuelta 0,0 % y -0,98. Nivel 4 cruza entero:
107,22 comidas (puerta 100) frente a 113,82 base134 y
98,58 con el bit silenciado en la 133, confianza
media al aplicar 0,655 y sorpresa media 0,167. Nivel
5 se recupera de 37,85 a 79,68 pero no cruza la
puerta 90 (94,08 en la 133, 94,28 base107),
supervivencia 100 %, confianza media 0,218 y sorpresa
media 0,308: el riesgo declarado se cumple, la rebaja
proporcional no basta, las rachas de confianza donde
el olor miente siguen empujando y la propia sorpresa
sube frente a base107 (0,217) porque el bit dudado
aun manda a ratos contra la direccion verdadera;
aptitud 4+5 281,56 frente a 245,66 base134 y 285,29
base107. Veredicto negativo bajo la puerta
pre-declarada: solo el nivel 5 no cruza;
supervivencia, herencia entera, nivel 4, bytes,
invertido y la 77 si. La duda distingue los niveles
(confianza 0,655 frente a 0,218) pero rebajar en
proporcion deja demasiado bit donde el olor miente.
Siguiente pieza que pide: que la duda calle del todo
al cruzar su cota (cerrojo de duda con la cota 0,3 de
la 82, sin constantes nuevas), o contar el bit de
"cerca" solo cuando moverse hacia lo sentido acerca
de verdad, la otra salida de la 134.
"""

from __future__ import annotations

from engine.nano_two_world_bits import (
    TwoWorldBitsFitnessStoreOrganism,
    TwoWorldBitsIdentityStoreOrganism)


class DoubtedNearBitMixin:
    """El bit de "cerca" manda lo que la duda deja libre."""

    def __init__(self, *args, doubted_near_bit: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.doubted_near_bit = doubted_near_bit
        # dosis: confianza al aplicar el bit de "cerca"
        self.near_trust_sum = 0.0
        self.near_trust_n = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   doubted_near_bit: bool = True, **kwargs):
        """Un recien nacido: hereda bits y duda, no el cerrojo."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            doubted_near_bit=doubted_near_bit, **kwargs)

    def near_trust(self) -> float:
        """Confianza libre en la escala de la 82, en [0, 1]."""
        # complemento del peso del gradiente entre sus
        # cotas 0,1 y 0,3, sin constantes nuevas
        return (0.3 - self.surprise_weight(self.surprise)) / 0.2

    @property
    def mean_near_trust(self):
        if self.near_trust_n == 0:
            return None
        return self.near_trust_sum / self.near_trust_n

    def act(self, sense: tuple) -> int:
        action = super().act(sense)
        if self.doubted_near_bit and self.two_world_bits \
                and self.danger_sensed and self.kind_bit \
                and self.keep_kind and sense[2] == 0 \
                and sense[0] != 0:
            self.near_trust_sum += self.near_trust()
            self.near_trust_n += 1
        return action

    def kind_bit_bonus(self, action: int) -> float:
        bonus = super().kind_bit_bonus(action)
        if self.doubted_near_bit and self.two_world_bits \
                and self.danger_sensed:
            # solo el bit de "cerca" se duda; el de clase
            # en bayas manda entero como la 134
            return bonus * self.near_trust()
        return bonus


class DoubtedNearBitIdentityStoreOrganism(
        DoubtedNearBitMixin,
        TwoWorldBitsIdentityStoreOrganism):
    """Bayas 134 con el bit de "cerca" dudado."""


class DoubtedNearBitFitnessStoreOrganism(
        DoubtedNearBitMixin,
        TwoWorldBitsFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

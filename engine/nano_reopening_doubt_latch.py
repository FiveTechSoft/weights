"""El cerrojo de duda se reabre en la cota baja (ronda 137).

Una frase: la duda entera calla el bit y la calma entera
lo devuelve, entre las dos cotas que ya existian.

Puerta de bayas entera desde la 132. Nivel 4/nivel 5 se
turnan: 133 silenciar al sentirse peligro (5 curado
94,08, 4 cayo 98,58); 134 dos conteos por mundo sentido
(4 curado 113,82, 5 cayo 37,85); 135 rebaja proporcional
por duda de direccion (4 cruza 107,22, 5 recupera a
79,68 sin cruzar 90); 136 cerrojo de duda sin reapertura
(5 curado 94,23, bayas 100 % aptitud 170,27, herencia
entera, invertido 100 %, pero 4 cae a 99,07 por 0,93
comidas: el cerrojo cierra en las 60 semillas tambien en
el 4, latido 44,28, y nacer con la duda de la fase 5 lo
cierra donde el olor dice verdad). Veredicto negativo.
La propia 136 pidio cerrojo con reapertura en la cota
baja de la 82, o contar el bit de "cerca" solo cuando
moverse hacia lo sentido acerca de verdad. La cadena
elige la primera: misma senal y mismas dos cotas.
Subir el mundo componiendo lado y clase en el anillo es
letal por geometria (humo de la 133); no se repite.

La pieza, sobre la 136 sin tocar clases anteriores,
sin op nuevo, sin constantes nuevas y sin bytes
nuevos, declarada antes de medir en round137/PLAN.md:
organismo de la 136 entero y una sola cosa cambia, el
cerrojo de duda ya no es para el resto de la vida.
Cierra como la 136 cuando la sorpresa de direccion
sostenida cruza la cota alta de la 82 (>= 0,3) tras el
cerrojo de peligro, y se reabre cuando la sorpresa cae
a la cota baja de la 82 (<= 0,1, donde el peso del
gradiente vuelve a ser minimo y la confianza de la 135
vuelve a 1). Entre las dos cotas conserva su estado:
histeresis con las dos cotas existentes, sin constante
nueva. Cerrado, el bit de "cerca" calla del todo como
la 136/133; abierto, manda entero como la 134. Solo
calla el bit de "cerca"; el de clase en bayas manda
entero. El cerrojo es estado vivo y no viaja: el
heredero nace sin el, pero con la sorpresa del padre
en el byte de duda heredado (84); si esa sorpresa cruza
la cota alta al sentirse el peligro cierra en los
primeros latidos, y si en el nivel 4 la sorpresa cae a
la cota baja, reabre y el bit vuelve a mandar donde el
olor dice verdad. Contar desenlaces no cambia: los dos
conteos cuentan, reinician epoca y viajan en los
mismos bytes; lo que se duda es mandar, no recordar.
Parametro reopening_doubt_latch: True candidato, False
es la 136 tal cual con bytes identicos;
doubt_latched_near_bit=False sigue siendo la 135,
doubted_near_bit=False la 134, two_world_bits=False la
133, danger_silences_bit=False la 132,
epoch_bit_travels=False la 131, epoch_kind_bit=False
la 130, own_kind_bit=False la 129 y kind_bit=False la
107. Sin clase inerte, congelado no cuenta pero el
bonus manda o calla al elegir, fresh nace con sorpresa
0 y los dos conteos a cero, sin cerrojo. Nadie dice que
nivel es cual ni si el olor miente: la duda sale de lo
que la propia vida anuncia y le pasa. Riesgos
declarados antes de medir: en nivel 5 la sorpresa puede
caer a <= 0,1 en rachas donde el olor miente y reabrir
el bit, devolviendo parte del cobro de la 135/134; en
nivel 4 la sorpresa puede no bajar nunca a <= 0,1 tras
el primer cierre (media 0,162 en la 136) y la pieza ser
la 136 en el 4; en entrenamiento reabrir en la fase 4 y
cerrar en la 5 cambia el almacen que viaja frente a la
136.

Medido en la ronda 137 (4560 pruebas, protocolo 86-97;
puerta 77 repetida): la histeresis cruza la puerta
entera. Base136 apagada reproduce la 136 cifra a cifra
(100 %, aptitud 170,27, valor200 23,78, dolores200
0,050, nivel 4 99,07, nivel 5 94,23, bytes 3001/3016)
y base107 la 107 (88,3 %, 13,72, -9,68, 96,60, 94,28,
3009/3012). El candidato entrena mejor que base136
(595,57 comidas y 12,15 dolores frente a 589,82 y
11,93, muertes 3,63 en ambos); primer cierre en el
latido 4008,98 del entrenamiento en las 60 semillas,
41,67 reaperturas y 1008,17 latidos cerrado al
entrenar, conteo de clase limpio ([219,83, 0, 0, 1,98],
signos del heredero 60/60) y de "cerca" de un solo
lado ([114,72, 0, 0, 0], share [+1, 0]). En bayas
sobrevive 100 % (puerta 90 %), come 120,22 con 0,12
dolores y aptitud 169,98, sobre el fresh con la pieza
(86,7 %, 102,57, 1,02, 143,87); pieza_apagada desde
sus bytes cae a 65,0 % y -2,25. Herencia entera:
valor200 23,67 frente a 17,68, comidas200 23,80 frente
a 19,68 y dolores200 0,067 frente a 1,000. Invertido
cruza entero (100 %, 120,47, 0,03, 170,40). Bytes
3004/3016 sin bytes nuevos y la 77 entera (0,934, azar
3,381, bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Sin clase 56,7 % y -40,33; clase
revuelta 0,0 % y -1,00. Nivel 4 se cura entero:
108,63 comidas (puerta 100) frente a 99,07 base136 y
96,60 base107, primer cierre en el latido 34,27 en las
60 semillas, 17,80 reaperturas, 199,63 latidos cerrado,
659,72 aplicaciones, confianza media 0,808. Nivel 5
cruza por 0,60: 90,60 comidas (puerta 90) frente a
94,23 base136 y 94,28 base107, primer cierre en el
latido 12,52, 25,83 reaperturas, 893,25 latidos
cerrado, 88,23 aplicaciones, confianza media 0,099;
aptitud 4+5 293,16 frente a 286,57 base136 y 285,29
base107. Veredicto POSITIVO bajo la puerta
pre-declarada: supervivencia, herencia entera, nivel
4, nivel 5, bytes, invertido y la 77 cruzan a la vez
por primera vez. La histeresis distingue donde el
cerrojo sin reapertura no podia: cerrado casi toda la
vida donde el olor miente (893 de 1000 latidos) y
abierto casi toda donde dice verdad (cerrado 200).
Siguiente pieza que pide: subir el mundo para obligar
a componer, con geometria no letal y esta puerta
entera como no-regresion.
"""

from __future__ import annotations

from engine.nano_doubt_latched_near_bit import (
    DoubtLatchedNearBitFitnessStoreOrganism,
    DoubtLatchedNearBitIdentityStoreOrganism)


class ReopeningDoubtLatchMixin:
    """El cerrojo de duda cierra en 0,3 y reabre en 0,1."""

    def __init__(self, *args,
                 reopening_doubt_latch: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.reopening_doubt_latch = reopening_doubt_latch
        # dosis viva: no viaja en los bytes
        self.doubt_reopenings = 0
        self.doubt_closed_steps = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   reopening_doubt_latch: bool = True,
                   **kwargs):
        """Un recien nacido: hereda bits y duda, no el cerrojo."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            reopening_doubt_latch=reopening_doubt_latch,
            **kwargs)

    def _doubt_latch(self) -> None:
        if not (self.reopening_doubt_latch
                and self.doubt_latched_near_bit
                and self.two_world_bits
                and self.danger_sensed):
            super()._doubt_latch()
            return
        if not self.doubt_latched and self.surprise >= 0.3:
            # la cota alta de la 82: duda entera, el bit
            # calla como la 136
            self.doubt_latched = True
            if self.doubt_latch_step is None:
                self.doubt_latch_step = self.steps
        elif self.doubt_latched and self.surprise <= 0.1:
            # la cota baja de la 82: calma entera, el bit
            # vuelve a mandar entero como la 134
            self.doubt_latched = False
            self.doubt_reopenings += 1

    def act(self, sense: tuple) -> int:
        action = super().act(sense)
        if self.reopening_doubt_latch and self.danger_sensed \
                and self.doubt_latched:
            self.doubt_closed_steps += 1
        return action


class ReopeningDoubtLatchIdentityStoreOrganism(
        ReopeningDoubtLatchMixin,
        DoubtLatchedNearBitIdentityStoreOrganism):
    """Bayas 136 con el cerrojo de duda que se reabre."""


class ReopeningDoubtLatchFitnessStoreOrganism(
        ReopeningDoubtLatchMixin,
        DoubtLatchedNearBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

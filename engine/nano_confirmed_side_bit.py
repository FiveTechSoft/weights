"""La celda confirmada por vida propia manda entera (139).

Una frase: lo heredado manda rebajado hasta probarlo; lo
vivido manda entero.

Puerta entera en la 137 (bayas 100 %, herencia entera,
nivel 4 108,63, nivel 5 90,60 por 0,60, invertido
100 %). La 138 subio el mundo a clase x lado: el fresh
con celdas por lado compone (95,0 %, 87,07 comidas,
signos 57/60), pero el heredero no cruza (61,7 %,
52,15 comidas, puerta 90 %/60; atrapado en el antipodo
por las celdas del padre en 23/60 semillas antes del
desenlace que reiniciaria la celda), y el nivel 5 cayo
a 89,53 por la rebaja por hambre x(1-hambre) del bonus
por celda, que tambien pagaban el fresh (bayas 63,3 %
frente a 86,7 % de la 137) y el entrenamiento. La
propia 138 pidio que la celda heredada sin confirmar
por vida propia mande rebajada y la propia entera, o
duda por ayuno sostenido; la cadena elige la primera:
la misma rebaja de la 138, solo donde hace falta.

La pieza, sobre la 138 sin tocar clases anteriores, sin
op nuevo, sin constantes nuevas y sin bytes nuevos,
declarada antes de medir en round139/PLAN.md: la
rebaja por hambre x(1-hambre) del bonus por celda solo
se aplica a la celda que en esta vida aun no ha tenido
un desenlace decisivo propio (comio o dolio al moverse
hacia lo sentido sin peligro, en esa celda lado x
clase). En cuanto la celda tiene un desenlace propio,
esta confirmada por vida propia y su bonus manda
entero, 0,3*share. Confirmacion por celda, estado vivo,
no viaja en los bytes: el heredero nace con las cuatro
celdas sin confirmar y el fresh con celdas a cero,
share 0, asi que antes de su primer desenlace no hay
bonus que rebajar y despues manda entero: el fresh no
paga la rebaja. En el entrenamiento las celdas se
confirman con los primeros desenlaces y el resto de la
vida el bonus manda entero. Contar desenlaces, reinicio
de epoca por celda (131), celdas en los mismos 8 bytes
contados de la 138, cerrojo de peligro y bit de
"cerca" (134-137): sin cambio. Parametro
confirmed_side_bit: True candidato, False es la 138
tal cual con bytes identicos. Sin clase inerte,
congelado no cuenta ni confirma. Nadie dice que clase
envenena por que lado. Riesgos declarados antes de
medir: el heredero en el mundo clase x lado nace igual
que en la 138 y la trampa del antipodo puede seguir
cobrando antes del primer desenlace; confirmar con un
solo desenlace da por propia una celda probada una vez,
con share casi toda heredada; entrenar con bonus entero
puede cobrar donde la rebaja ayudaba (la 138 entreno
sin muertes) y cambia el almacen que viaja.

Medido en la ronda 139 (5160 pruebas, protocolo 86-97
mas mundo clase x lado; puerta 77 repetida): todo
cruza menos el heredero del mundo nuevo. Base138
apagada reproduce la 138 cifra a cifra (bayas 100 %,
119,95 comidas, 0,18 dolores, aptitud 169,58,
valor200 23,20, dolores200 0,167, nivel 4 108,47,
nivel 5 89,53, mundo nuevo 61,7 % y 52,15 comidas,
bytes 3020/3024) y base107 la 107 (88,3 %, 51,22,
40,83, 13,72, -9,68, 96,60, 94,28, 3009/3012). El
candidato entrena peor, riesgo declarado cumplido
(550,33 comidas, 11,93 dolores y 5,35 muertes frente
a 672,67, 16,30 y 0 base138), celdas limpias del mundo
viejo en 60/60 y confirmadas al cerrar el
entrenamiento en 60/60; el heredero nace sin confirmar
en 60/60. Bayas 100 %, 120,28 comidas, 0,05 dolores,
aptitud 170,18; herencia entera (valor200 23,65 frente
a 8,32 del fresh, comidas200 23,68 frente a 11,48,
dolores200 0,017 frente a 1,583); invertido entero
(100 %, 120,07, 0,07, 169,93); bytes 3007/3024 sin
bytes nuevos; la 77 entera (0,934, azar 3,381, bytes
924, edicion 100 %/0, vueltas 0,458/0,186). Nivel 4
108,60 y nivel 5 se cura: 90,77 frente a 89,53
base138 y puerta 90. En el mundo clase x lado el
heredero sube a 66,7 % y 55,28 comidas con 1,12
dolores, signos 40/60, sin cruzar la puerta 90 %/60;
pieza_apagada 25,0 % y 36,93 dolores, sin_clase
28,3 %, clase_revuelta 0,0 %, gradiente 26,7 %. El
fresh compone mejor que en la 138: 96,7 %, 88,62
comidas, 2,00 dolores, signos 58/60; ley invertida
fresh 96,7 %, heredero 65,0 %. Veredicto negativo bajo
la puerta pre-declarada: solo el mundo nuevo no cruza.
Confirmar compra el nivel 5 y un poco de heredero,
pero la trampa sigue antes del primer desenlace: las
celdas oeste solo se confirman en el 73 % y el 67 %
de las semillas. Siguiente pieza que pide: duda por
ayuno sostenido que calle la regla heredada hasta
probar, la otra salida de la 138.
"""

from __future__ import annotations

from engine.nano_kind_bit import KIND_BIT_WEIGHT
from engine.nano_side_kind_bit import (
    SideKindBitFitnessStoreOrganism,
    SideKindBitIdentityStoreOrganism)


class ConfirmedSideBitMixin:
    """Rebaja por hambre solo en la celda no confirmada."""

    def __init__(self, *args,
                 confirmed_side_bit: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.confirmed_side_bit = confirmed_side_bit
        # confirmada = desenlace decisivo propio en la
        # celda en esta vida; estado vivo, no viaja
        self.side_cell_confirmed = [
            [False, False], [False, False]]

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   confirmed_side_bit: bool = True,
                   **kwargs):
        """Nace con las celdas heredadas sin confirmar."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            confirmed_side_bit=confirmed_side_bit, **kwargs)

    def kind_bit_bonus(self, action: int) -> float:
        if not self.confirmed_side_bit:
            return super().kind_bit_bonus(action)
        if not self._side_active():
            # tras el cerrojo de peligro manda el bit de
            # "cerca" de la 134-137, como en la 138: la
            # clase de la 138 delega igual
            return super().kind_bit_bonus(action)
        if not self.store.history:
            return 0.0
        sense = self.store.history[-1]
        if sense >= 6:
            return super().kind_bit_bonus(action)
        direction = sense // 2 - 1
        if direction == 0 or action == 0:
            return 0.0
        side = 1 if direction > 0 else 0
        kind = sense % 2
        share = self.side_kind_shares()[side][kind]
        # lo heredado sin confirmar manda rebajado por el
        # hambre, como la 138; lo confirmado por vida
        # propia manda entero
        factor = 1.0 if self.side_cell_confirmed[side][kind] \
            else (1.0 - self.hunger)
        bonus = KIND_BIT_WEIGHT * share * factor
        if action == direction:
            return bonus
        return -bonus

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool,
                      approach: int = 0) -> None:
        if self.confirmed_side_bit and self._side_active() \
                and self.learn and sense[2] == 0 \
                and sense[0] != 0 and action == sense[0] \
                and (ate or hurt):
            side = 1 if sense[0] > 0 else 0
            kind = 1 if sense[1] else 0
            self.side_cell_confirmed[side][kind] = True
        super().live_one_step(sense, action, ate, hurt,
                              approach)


class ConfirmedSideBitIdentityStoreOrganism(
        ConfirmedSideBitMixin,
        SideKindBitIdentityStoreOrganism):
    """Bayas 138 con la celda confirmada mandando entera."""


class ConfirmedSideBitFitnessStoreOrganism(
        ConfirmedSideBitMixin,
        SideKindBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

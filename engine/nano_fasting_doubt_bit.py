"""Duda por ayuno sostenido: la heredada calla (140).

Una frase: si la regla heredada fuera cierta para este
mundo, ya habria comido; el ayuno sostenido es la duda
sentida.

Puerta entera en la 137. La 138 subio el mundo a clase x
lado (fresh compone 95,0 %; heredero 61,7 % atrapado en
el antipodo por las celdas del padre; nivel 5 cayo a
89,53 por la rebaja por hambre). La 139 confirmo la
celda por vida propia (rebaja solo sin confirmar): bayas
100 % aptitud 170,18, herencia entera, nivel 4 108,60,
nivel 5 curado 90,77, invertido entero, fresh compone
mejor 96,7 %, pero el heredero clase x lado solo sube a
66,7 % y 55,28 comidas (puerta 90 %/60); la trampa sigue
antes del primer desenlace, celdas oeste confirmadas
solo en 73 % y 67 % de semillas. Entrenar cobro (5,35
muertes frente a 0). La propia 139 pidio duda por ayuno
sostenido que calle la regla heredada hasta probar, la
otra salida de la 138; la cadena elige esa. Rebajar no
basta porque el heredero atrapado nunca llega al
desenlace que confirmaria o reiniciaria la celda
equivocada; oscila evitando. Lo que siente sin que nadie
se lo diga es el ayuno.

La pieza, sobre la 139 sin tocar clases anteriores, sin
op nuevo, sin constantes nuevas y sin bytes nuevos,
declarada antes de medir en round140/PLAN.md: se cuentan
los latidos propios sin comer en esta vida (ayuno; se
reinicia al comer, estado vivo, no viaja). Mientras el
ayuno no llega al ritmo de consolidacion ya existente en
el organismo (50 latidos, el de escribir reglas desde la
78), todo es la 139: celda sin confirmar manda rebajada
x(1-hambre), confirmada manda entera. En cuanto el ayuno
alcanza 50 latidos, la celda sin confirmar calla del
todo (bonus 0) hasta probar: hasta que un desenlace
propio la confirme (y entonces manda entera como la 139)
o hasta comer, que reinicia el ayuno y devuelve la
rebaja a las celdas aun sin confirmar. La celda
confirmada por vida propia nunca calla por ayuno. El
fresh no paga: sus celdas sin confirmar tienen share 0.
Tras el cerrojo de peligro manda el bit de "cerca"
(134-137) sin cambio; la duda por ayuno solo calla la
celda de clase x lado sin confirmar, antes del cerrojo.
Contar desenlaces, reinicio de epoca por celda (131),
confirmacion (139), 8 bytes de celdas: sin cambio.
Parametro fasting_doubt_bit: True candidato, False es
la 139 tal cual con bytes identicos. Sin clase inerte,
congelado no cuenta ni confirma ni ayuna. Nadie dice que
clase envenena por que lado ni que el mundo cambio: el
ayuno lo siente el cuerpo. Riesgos declarados antes de
medir: callar no basta si el almacen solo tambien oscila
o se envenena (pieza_apagada 25,0 % y 36,93 dolores en
el mundo nuevo); 50 latidos desde el nacimiento dejan
el hambre en ~0,55 al callar y probar puede tardar; en
el entrenamiento no comer 50 latidos puede pasar y
cambia el almacen que viaja; comer reinicia el ayuno y
la trampa puede repetirse por episodios.

Medido en la ronda 140 (5160 pruebas, protocolo 86-97
mas mundo clase x lado; puerta 77 repetida): la puerta
entera cruza tambien en el mundo nuevo. Base139 apagada
reproduce la 139 cifra a cifra (bayas 100 %, 120,28
comidas, 0,05 dolores, aptitud 170,18, valor200 23,65,
dolores200 0,017, nivel 4 108,60, nivel 5 90,77, mundo
nuevo 66,7 % y 55,28 comidas, bytes 3007/3024) y
base107 la 107 (88,3 %, 51,22, 40,83, 13,72, -9,68,
96,60, 94,28, 3009/3012). El candidato entrena identico
a base139 (550,33 comidas, 11,93 dolores, 5,35 muertes;
celdas calladas por ayuno al entrenar 0,18 de media: las
celdas se confirman antes de ayunar) y en el protocolo
viejo es la 139 cifra a cifra, porque el ayuno maximo
del heredero en bayas es 17,18 latidos y nunca llega a
50: bayas 100 %, herencia entera (valor200 23,65 frente
a 8,32 del fresh, comidas200 23,68 frente a 11,48,
dolores200 0,017 frente a 1,583), nivel 4 108,60,
nivel 5 90,77, invertido entero (100 %, 120,07, 0,07,
169,93), bytes 3007/3024 sin bytes nuevos, la 77 entera
(0,934, azar 3,381, bytes 924, edicion 100 %/0, vueltas
0,458/0,186). En el mundo clase x lado el heredero
cruza entero: supervivencia 95,0 % (puerta 90 %), 83,20
comidas (puerta 60), 1,45 dolores (puerta 10), aptitud
127,80, signos de celda correctos 57/60, celdas oeste
confirmadas en el 100 % y el 95 % de las semillas,
ayuno maximo 65,07 latidos y 17,03 latidos con la celda
callada de media; pieza_apagada 25,0 % y 36,93 dolores,
sin_clase 28,3 %, clase_revuelta 0,0 %, gradiente
26,7 %. El fresh compone igual que en la 139 (96,7 %,
88,62 comidas, 2,00 dolores, signos 58/60: sus celdas
sin confirmar tienen share 0 y callarlas no cambia
nada); ley invertida heredero 91,7 % y 79,43 comidas,
fresh 96,7 %. Veredicto POSITIVO bajo la puerta
pre-declarada: bayas, herencia entera, nivel 4, nivel
5, bytes, invertido, la 77 y el mundo clase x lado
cruzan a la vez. El ayuno sostenido distingue la regla
heredada falsa para este mundo sin que nadie lo diga:
donde la regla acierta se come y nunca calla; donde
atrapa, el cuerpo ayuna, la regla calla y el heredero
prueba. Siguiente pieza que pide: subir el mundo otra
vez para obligar a componer mas (otra dimension o ley
que cambie en vida), con esta puerta entera como
no-regresion.
"""

from __future__ import annotations

from engine.nano_confirmed_side_bit import (
    ConfirmedSideBitFitnessStoreOrganism,
    ConfirmedSideBitIdentityStoreOrganism)

# el ritmo de consolidacion ya existente en el organismo
# (escribir reglas cada 50 latidos, desde la 78): el
# ayuno sostenido se mide en ese ritmo, sin constante
# nueva
FASTING_DOUBT_STEPS = 50


class FastingDoubtBitMixin:
    """La celda sin confirmar calla tras ayunar 50."""

    def __init__(self, *args,
                 fasting_doubt_bit: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.fasting_doubt_bit = fasting_doubt_bit
        # latidos propios sin comer en esta vida; estado
        # vivo, no viaja en los bytes
        self.fasting_steps = 0
        self.fasting_max = 0
        self.fasting_silenced = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   fasting_doubt_bit: bool = True, **kwargs):
        """Nace sin ayuno: la duda se gana viviendo."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            fasting_doubt_bit=fasting_doubt_bit, **kwargs)

    def kind_bit_bonus(self, action: int) -> float:
        if not self.fasting_doubt_bit \
                or self.fasting_steps < FASTING_DOUBT_STEPS:
            return super().kind_bit_bonus(action)
        if not self._side_active():
            # tras el cerrojo de peligro manda el bit de
            # "cerca" de la 134-137, como en la 138/139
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
        if self.side_cell_confirmed[side][kind]:
            # lo vivido manda entero tambien hambriento
            return super().kind_bit_bonus(action)
        # ayuno sostenido: la regla heredada sin confirmar
        # calla hasta probar
        if action == direction:
            self.fasting_silenced += 1
        return 0.0

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool,
                      approach: int = 0) -> None:
        if self.fasting_doubt_bit and self.learn:
            if ate:
                self.fasting_steps = 0
            else:
                self.fasting_steps += 1
                self.fasting_max = max(
                    self.fasting_max, self.fasting_steps)
        super().live_one_step(sense, action, ate, hurt,
                              approach)


class FastingDoubtBitIdentityStoreOrganism(
        FastingDoubtBitMixin,
        ConfirmedSideBitIdentityStoreOrganism):
    """Bayas 139 con duda por ayuno sostenido."""


class FastingDoubtBitFitnessStoreOrganism(
        FastingDoubtBitMixin,
        ConfirmedSideBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

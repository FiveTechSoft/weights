"""El heredero prueba antes solo si le dolio hace poco (ronda 171).

Una frase: quien nacio de bytes prueba el lado
menos malo desde racha 5 sin salida solo si el
ultimo dolor fue hace <= 50 latidos; sin dolor
reciente calla como la 169. Entrenando y fresh
prueban como la 170.

La 170 cerro NEGATIVA (heredero prueba un latido
antes: dolores largos 10,52 a 9,95 cruzan su
umbral primera vez en la linea, cobra
supervivencia en deriva, larga heredero 78,3 %,
vieja 86,7 %, fresh 88,3 %/10,25, nivel 5
91,08; suite 2857), empujada como 55efe61. Humo
previo (20 semillas, variantes solo en evaluacion
salvo candidatos enteros, sin puerta medida,
declarado en round171/PLAN.md): escalar el bonus
de la prueba a racha 5 no mueve nada, el bonus ya
satura el argmax; probar antes solo con hambre,
solo las primeras veces o solo con espera
pendiente devuelve la 169 o cobra; probar antes
tambien fresh cobra dolores fresh; bonus, dados
y espera de fresh cobran o apenas mueven; partir
otra vez y decaimiento cobran supervivencia;
sostenida desde 7 no mueve. Probar antes solo si
dolio en los ultimos 50 latidos sube la larga del
heredero a 90 %, 74,65 comidas, 9,75 dolores,
con vieja, fresh y nivel 5 como la 169/170; solo
si no dolio en 50 cobra. La cadena elige un solo
cambio: entrenando y fresh como la 170, y quien
nace de bytes deja de callar un latido antes solo
con dolor reciente.

La pieza, sobre la 170 sin tocar clases
anteriores, sin op nuevo y sin bytes nuevos:
escritura local, escritura entera en la
sostenida, prueba sostenida, duplicado a racha
12, duplicado temprano a racha 4, raiz del
hambre, espera tras doler, espera del heredero
solo donde la clase manda, heredero sin dados
en peligro, regla del heredero x1,05, dados del
heredero x1,1, heredero parte a racha 10,
heredero prueba a racha 5, dados tarde, regla
suave y partido heredado/propio intactos salvo
la condicion de dolor reciente. Parametro
heir_hurt_probe_bit: True candidato, False es la
170 tal cual con bytes identicos. Sin clase
inerte; congelado no entra; dosis contada en
latidos de prueba del heredero a racha 5 con
dolor reciente; nada nuevo viaja, el nacimiento
no viaja en los bytes y el dolor reciente
tampoco. Riesgos declarados antes de medir: el
humo sube supervivencia pero devuelve los
dolores a los de la 169, puede no bastar en la
mezcla larga y fresh queda como la 170; el nivel
5 ya cruzado no debe perderse; heredero y fresh
largos del humo 90 %/95 % con dolores
9,75/10,45 frente a puerta 90 % y 10; distinguir
por el nacimiento es estado vivo, no sentido,
aunque el dolor reciente si es sentido; clase
revuelta puede probar antes sobre azar; bayas e
invertido del heredero no se midieron en el humo.

Medidas (demo en round171/demo171.py, 7080 pruebas;
puerta 77 repetida): base170 apagada reproduce la
170 cifra a cifra (bayas 100 %, 119,75 comidas,
0,47 dolores, aptitud 168,82, valor200 22,783,
nivel 4 110,75, nivel 5 91,08, clase x lado
96,7 % y 86,52, ley cambiante 96,7 % y 84,03,
dos veces 96,7 % y 81,40, deriva vieja 86,7 % y
73,87, deriva larga 78,3 % y 67,03, bytes
3021/3024) y base107 la 107 (88,3 %, 51,22,
40,83, 13,72, -9,68, 96,60, 94,28, 3009/3012).
Entrenando cifra a cifra como la 170: 0,017
muertes, 672,03 comidas, 35,38 dolores, bytes
3021/3024. Bayas 100 %, 119,88 comidas, 0,42
dolores, aptitud 169,05, herencia entera
(valor200 22,933 frente a 6,25, comidas200
23,667 frente a 9,983, dolores200 0,367 frente
a 1,867; fresh en bayas 53,3 %), nivel 4
110,75, nivel 5 91,08 (puerta 90, sigue
cruzando), invertido entero (100 %, 119,43,
3,07, 163,30), la 77 entera (0,934, azar 3,381,
bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Clase x lado heredero 95,0 %,
84,98, 2,45, signos 57/60; fresh 100 %, 91,28.
Ley cambiante heredero 95,0 %, 82,83, 4,35;
fresh 100 %, 88,93. Dos veces heredero 95,0 %,
80,13, 6,25; fresh 100 %, 86,60. Ley que nace
invertida heredero 98,3 %, 84,15, 4,35; fresh
100 %, 87,80, 4,35. Deriva vieja heredero
86,7 % (puerta 90 %), 74,10 comidas, 7,95
dolores; fresh 96,7 %, 82,55, 7,73: la vieja
sigue sin cruzar, como la 170. Deriva larga
350-650: heredero 80,0 % (puerta 90 %), 67,82
comidas, 10,18 dolores (puerta 10), aptitud
87,45; fresh 88,3 %, 75,73 comidas, 10,25
dolores, cifra a cifra como la 170;
pieza_apagada 28,3 % probando antes sin clase,
sin_clase 25,0 %, clase_revuelta 6,7 %,
gradiente 30,0 %. Dosis: 0,65 latidos en deriva
larga, 0,55 en la vieja, 0,45 en clase x lado,
0,55 en bayas, 0 en niveles 4 y 5.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
No cruza la deriva larga heredero y fresh
(80,0 %/88,3 % frente a 90 %, dolores
10,18/10,25 frente a 10) ni la deriva vieja
heredero (86,7 % frente a 90 %); todo lo demas
si, incluido el nivel 5 (91,08 frente a 90).
Probar antes solo tras dolor reciente recupera
una semilla larga frente a la 170 y las bayas de
la 169, pero devuelve los dolores largos sobre
el umbral (9,95 a 10,18) y los mundos de lado a
95,0 %: la condicion reparte el cobro entre
supervivencia y dolores sin quitarlo. La dosis
del humo no generaliza. Siguiente, que la cadena
elija: bajar dolores sin cobrar supervivencia en
la mezcla larga, con esta puerta entera como
no-regresion y el nivel 5 ya cruzado que no
perder. 10 tests nuevos; suite 2867 en verde, 27 saltados.
"""

from __future__ import annotations

from engine.nano_heir_sustained_probe_bit import (
    HEIR_SUSTAINED_PROBE_STREAK,
    HeirSustainedProbeBitFitnessStoreOrganism,
    HeirSustainedProbeBitIdentityStoreOrganism)

HEIR_HURT_PROBE_WINDOW = 50


class HeirHurtProbeBitMixin:
    """Heredero: prueba a racha 5 solo con dolor reciente."""

    def __init__(self, *args,
                 heir_hurt_probe_bit: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.heir_hurt_probe_bit = heir_hurt_probe_bit
        self.heir_hurt_probe_steps = 0
        self.steps_since_hurt = HEIR_HURT_PROBE_WINDOW + 1

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   heir_hurt_probe_bit: bool = True,
                   **kwargs):
        """Nace heredero; nacimiento y dolor no viajan."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            heir_hurt_probe_bit=heir_hurt_probe_bit,
            **kwargs)

    def live_one_step(self, sense, action, ate, hurt,
                      approach=0):
        result = super().live_one_step(
            sense, action, ate, hurt, approach)
        if hurt:
            self.steps_since_hurt = 0
        elif self.steps_since_hurt <= HEIR_HURT_PROBE_WINDOW:
            self.steps_since_hurt += 1
        return result

    def kind_bit_bonus(self, action: int) -> float:
        if self.heir_hurt_probe_bit \
                and self.born_from_bytes and self.learn \
                and self.keep_kind \
                and self.no_exit_streak \
                == HEIR_SUSTAINED_PROBE_STREAK:
            if self.steps_since_hurt > HEIR_HURT_PROBE_WINDOW:
                # Sin dolor reciente: a racha 5 calla
                # como la 169, sin la prueba temprana.
                saved = self.heir_sustained_probe_bit
                self.heir_sustained_probe_bit = False
                try:
                    return super().kind_bit_bonus(action)
                finally:
                    self.heir_sustained_probe_bit = saved
            bonus = super().kind_bit_bonus(action)
            if bonus != 0.0:
                history = self.store.history
                if history and history[-1] < 6 \
                        and action == history[-1] // 2 - 1:
                    self.heir_hurt_probe_steps += 1
            return bonus
        return super().kind_bit_bonus(action)


class HeirHurtProbeBitIdentityStoreOrganism(
        HeirHurtProbeBitMixin,
        HeirSustainedProbeBitIdentityStoreOrganism):
    """Bayas 170 con prueba temprana solo tras dolor."""


class HeirHurtProbeBitFitnessStoreOrganism(
        HeirHurtProbeBitMixin,
        HeirSustainedProbeBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

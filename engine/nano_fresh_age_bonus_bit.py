"""El fresh adulto escucha la regla mas bajo (ronda 172).

Una frase: quien no nacio de bytes y explora
poco (epsilon 0,02) cuenta latidos adultos y
desde el 500 su bonus de clase se multiplica
por 0,95. Entrenando (epsilon 0,1) y heredero
escuchan como la 171.

La 171 cerro NEGATIVA (probar antes solo tras
dolor reciente: recupera una semilla larga,
devuelve dolores sobre el umbral 10,18, larga
heredero 80,0 %, vieja 86,7 %, fresh
88,3 %/10,25, nivel 5 91,08; suite 2867), con
el push lanzado y tarjeta pendiente al empezar;
HEAD remoto al empezar 55efe61. Humo previo
(20 semillas, variantes solo en evaluacion salvo
candidatos enteros, sin puerta medida, declarado
en round172/PLAN.md): ventana de dolor
10/25/100/200, contar dolores y sin comida tras
el dolor cifra a cifra como la base, con comida
tras el dolor cobra, probar antes tambien fresh
cobra dolores fresh; dados por edad cobran
supervivencia vieja o dolores, mas dados de
joven cobra; espera, epsilon, bonus, decaimiento
y saltar decisivos cobran o no mueven. Bonus
x0,95 desde el latido 500 baja dolores largos
fresh de 10,45 a 10,35 sin cobrar supervivencia
ni nivel 5, y solo fresh deja heredero y vieja
cifra a cifra como la base; desde 300 da lo
mismo, desde 700 no mueve, x0,97 no mueve, x0,9
cobra en la vieja fresh. Entero tambien
entrenando cobra supervivencia del heredero
porque entrenando tambien envejece y los bytes
cambian. La cadena elige un solo cambio: la
dosis solo del fresh adulto.

La pieza, sobre la 171 sin tocar clases
anteriores, sin op nuevo y sin bytes nuevos:
escritura local, escritura entera en la
sostenida, prueba sostenida, duplicado a racha
12, duplicado temprano a racha 4, raiz del
hambre, espera tras doler, espera del heredero
solo donde la clase manda, heredero sin dados
en peligro, regla del heredero x1,05, dados del
heredero x1,1, heredero parte a racha 10,
heredero prueba a racha 5 con dolor reciente,
dados tarde, regla suave y partido
heredado/propio intactos salvo el bonus del
fresh adulto. Parametro fresh_age_bonus_bit:
True candidato, False es la 171 tal cual con
bytes identicos. Sin clase inerte; congelado
no entra; dosis contada en latidos del fresh
adulto con la regla atenuada; nada nuevo viaja,
la edad no viaja en los bytes. Riesgos
declarados antes de medir: el humo baja dolores
fresh solo 0,10 y no mueve supervivencia ni
heredero, puede no bastar en la mezcla larga;
el nivel 5 ya cruzado no debe perderse; heredero
y fresh largos del humo 90 %/95 % con dolores
9,75/10,35 frente a puerta 90 % y 10; distinguir
fresh adulto por epsilon es estado vivo del
protocolo, no sentido, aunque la edad si es
vivida; clase revuelta puede atenuar sobre azar;
bayas e invertido del fresh no se midieron en
el humo.

Medidas (demo en round172/demo172.py, 7080 pruebas;
puerta 77 repetida; reanudada desde checkpoint
tras un reinicio en la semilla 5): base171
apagada reproduce la 171 cifra a cifra (bayas
100 %, 119,88 comidas, 0,42 dolores, aptitud
169,05, valor200 22,933, nivel 4 110,75, nivel 5
91,08, clase x lado 95,0 % y 84,98, ley
cambiante 95,0 % y 82,83, dos veces 95,0 % y
80,13, deriva vieja 86,7 % y 74,10, deriva
larga 80,0 % y 67,82, bytes 3021/3024) y
base107 la 107 (88,3 %, 51,22, 40,83, 13,72,
-9,68, 96,60, 94,28, 3009/3012). Entrenando
cifra a cifra como la 171: 0,017 muertes,
672,03 comidas, 35,38 dolores, bytes
3021/3024. Bayas 100 %, 119,88 comidas, 0,42
dolores, aptitud 169,05, herencia entera
(valor200 22,933 frente a 6,25, comidas200
23,667 frente a 9,983, dolores200 0,367 frente
a 1,867; fresh en bayas 53,3 %), nivel 4
110,75, nivel 5 91,08 (puerta 90, sigue
cruzando), invertido entero (100 %, 119,43,
3,07, 163,30), la 77 entera (0,934, azar 3,381,
bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Heredero cifra a cifra como la
171 en todo: clase x lado 95,0 %, 84,98, 2,45,
signos 57/60; ley cambiante 95,0 %, 82,83,
4,35; dos veces 95,0 %, 80,13, 6,25; ley que
nace invertida 98,3 %, 84,15, 4,35. Fresh:
clase x lado 100 %, 91,28, 2,50; cambiante
100 %, 88,92, 4,50; dos veces 100 %, 86,60,
6,50; nace invertida 100 %, 87,80, 4,35.
Deriva vieja heredero 86,7 % (puerta 90 %),
74,10 comidas, 7,95 dolores; fresh 96,7 %,
82,60 comidas, 7,73 dolores: la vieja sigue
sin cruzar. Deriva larga 350-650: heredero
80,0 % (puerta 90 %), 67,82 comidas, 10,18
dolores (puerta 10), aptitud 87,45; fresh
88,3 %, 75,80 comidas, 10,18 dolores;
pieza_apagada 28,3 %, sin_clase 25,0 %,
clase_revuelta 6,7 %, gradiente 30,0 %. Dosis
fresh: 445,32 latidos atenuados en deriva
larga, 484,30 en la vieja, 501,00 en mundos de
lado, 267,20 en bayas, 0 en heredero y niveles.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
No cruza la deriva larga heredero y fresh
(80,0 %/88,3 % frente a 90 %, dolores
10,18/10,18 frente a 10) ni la deriva vieja
heredero (86,7 % frente a 90 %); todo lo demas
si, incluido el nivel 5 (91,08 frente a 90).
El fresh adulto atenuando baja dolores largos
fresh de 10,25 a 10,18 y sube comidas de 75,73
a 75,80 sin cobrar supervivencia ni heredero,
pero no basta: la atenuacion reparte una
ganancia pequena sin tocar el cuello, que sigue
en supervivencia en deriva. La dosis del humo
generaliza en direccion y no en magnitud.
Siguiente, que la cadena elija: bajar dolores
sin cobrar supervivencia en la mezcla larga,
con esta puerta entera como no-regresion y el
nivel 5 ya cruzado que no perder. 10 tests
nuevos; suite 2877 en verde, 27 saltados.
"""

from __future__ import annotations

from engine.nano_heir_hurt_probe_bit import (
    HeirHurtProbeBitFitnessStoreOrganism,
    HeirHurtProbeBitIdentityStoreOrganism)

FRESH_AGE_BONUS_STEP = 500
FRESH_AGE_BONUS_SCALE = 0.95
FRESH_AGE_EPSILON = 0.02


class FreshAgeBonusBitMixin:
    """Fresh adulto: bonus de clase x0,95 desde 500."""

    def __init__(self, *args,
                 fresh_age_bonus_bit: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.fresh_age_bonus_bit = fresh_age_bonus_bit
        self.fresh_age_bonus_steps = 0
        self.adult_steps = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   fresh_age_bonus_bit: bool = True,
                   **kwargs):
        """Nace heredero; la edad no viaja en bytes."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            fresh_age_bonus_bit=fresh_age_bonus_bit,
            **kwargs)

    def _adult_fresh(self) -> bool:
        return self.fresh_age_bonus_bit \
            and not self.born_from_bytes and self.learn \
            and self.keep_kind \
            and self.epsilon <= FRESH_AGE_EPSILON

    def live_one_step(self, sense, action, ate, hurt,
                      approach=0):
        result = super().live_one_step(
            sense, action, ate, hurt, approach)
        if self._adult_fresh():
            self.adult_steps += 1
            if self.adult_steps >= FRESH_AGE_BONUS_STEP:
                self.fresh_age_bonus_steps += 1
        return result

    def kind_bit_bonus(self, action: int) -> float:
        bonus = super().kind_bit_bonus(action)
        if self._adult_fresh() \
                and self.adult_steps >= FRESH_AGE_BONUS_STEP:
            return bonus * FRESH_AGE_BONUS_SCALE
        return bonus


class FreshAgeBonusBitIdentityStoreOrganism(
        FreshAgeBonusBitMixin,
        HeirHurtProbeBitIdentityStoreOrganism):
    """Bayas 171 con el fresh adulto atenuando."""


class FreshAgeBonusBitFitnessStoreOrganism(
        FreshAgeBonusBitMixin,
        HeirHurtProbeBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

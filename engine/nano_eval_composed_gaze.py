"""La mirada compuesta solo en el heredero (ronda 121).

Una frase: el padre imagina solo el sentido y el hijo,
con el mapa del padre, imagina el estado compuesto.

La 120 probo la mirada imaginada compuesta --estado
(resultado anterior, sentido), 60 estados en vez de los
12 de la 91-- durante toda la vida y fue negativa
(86,7 %): el cobro vino del mapa entrenado imaginando
compuesto (pieza_apagada sobre esos bytes, con la
mirada vieja, 76,7 %) y encender la pieza al evaluar
compro diez puntos de vida sobre su propio mapa sin
llegar a la 107. Lo que dejo fue esta pieza. Espejo de
la 113, la 115 y la 119, reutilizando la pieza de la
120 sin tocarla: entrenar y guardar es la 107 tal cual,
byte a byte (padre con composed_gaze apagado, la
mirada de la 91 sobre solo el sentido); al reconstruir
desde esos mismos bytes, y solo entonces, la mirada
imaginada del heredero compone el estado, con la
transicion, el precio entero de aptitud, el descuento
0,9 y el refresco cada 50 latidos de la 120. Quien no
nace de bytes imagina como la 107. Sin constantes
nuevas. Parametro eval_composed_gaze: True candidato,
False es la 107 tal cual desde los mismos bytes.

Medido en la ronda 121 (4020 pruebas, protocolo 86-97;
puerta 77 repetida; una primera corrida murio en un
reinicio del runtime sin resultados y se relanzo limpia
entera): componer solo en el heredero compra aptitud y
cobra vida. Base107 y pieza_apagada desde los mismos
bytes reproducen la 107 cifra a cifra (88,3 %, aptitud
13,72, valor200 -9,68, nivel 4 96,60, bytes 3005/3008).
El candidato (futuro imaginado medio 0,764 en bayas)
sobrevive 85,0 % (puerta 90 %), come 48,78 con 36,83
dolores, aptitud 17,62 sobre el gradiente solo (-4,77);
herencia mejora y no pasa (valor200 -8,17 frente a
-5,62 del fresh; dolores200 9,33 frente a 7,82;
comidas200 10,50 frente a 10,02). Sin clase 48,3 % y
-44,32, clase revuelta 66,7 % y -28,48: la identidad
sigue siendo la causa. El invertido cruza entero
(93,3 %, aptitud 1,63). Nivel 4 96,55 (puerta 100),
nivel 5 95,03, dolores 1,87/1,20, aptitud 4+5 285,45
frente a 285,29 de base107. La 77 entera (0,934, azar
3,381, bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Veredicto negativo: supervivencia,
herencia y nivel 4 no cruzan; bytes, invertido y la 77
si. La mirada compuesta queda agotada en sus dos formas
(toda la vida 86,7 % en la 120, solo heredero 85,0 %):
componer el estado imaginado hace al heredero valer mas
y dolerse menos pronto, pero morir mas, sobre el mapa
limpio del padre igual que sobre el suyo. Siguiente:
salir a otro frente.
"""

from __future__ import annotations

from engine.nano_composed_gaze import (
    ComposedGazeFitnessStoreOrganism,
    ComposedGazeIdentityStoreOrganism)


class EvalComposedGazeMixin:
    """Padre 107 apagado; heredero imagina compuesto."""

    def __init__(self, *args, eval_composed_gaze: bool = True,
                 **kwargs):
        kwargs.pop("composed_gaze", None)
        super().__init__(*args, composed_gaze=False, **kwargs)
        self.eval_composed_gaze = eval_composed_gaze

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   eval_composed_gaze: bool = True, **kwargs):
        """Un recien nacido que enciende la pieza al nacer."""
        kwargs.pop("composed_gaze", None)
        heir = super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            composed_gaze=eval_composed_gaze, **kwargs)
        heir.eval_composed_gaze = eval_composed_gaze
        heir.composed_gaze = eval_composed_gaze
        return heir


class EvalComposedGazeIdentityStoreOrganism(
        EvalComposedGazeMixin, ComposedGazeIdentityStoreOrganism):
    """Bayas 107; solo el heredero imagina compuesto."""


class EvalComposedGazeFitnessStoreOrganism(
        EvalComposedGazeMixin, ComposedGazeFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

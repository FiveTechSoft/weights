"""Filtrar el gradiente solo en el heredero (ronda 128).

Una frase: el padre empuja como la 107 y el hijo, con el
mapa del padre, no deja que el gradiente empuje hacia lo
que el almacen anuncia que duele mas que alimenta.

La 126 filtro el bonus toda la vida (70,0 % frente a
88,3 % base107, aptitud 21,15) y la 127 solo ante dolor
seguro, casi inerte en el heredero (88,3 %). Queda la
forma que la 127 pidio, espejo de la 113/115/119/121/123/
125 reutilizando la pieza de la 126 sin tocarla: entrenar
y guardar es la 107 byte a byte (padre con
filtered_gradient apagado); al reconstruir desde esos
bytes, y solo entonces, el heredero anula el bonus cuando
el almacen anuncia mas doler que comer. Quien no nace de
bytes empuja como la 107. Sin constantes nuevas. Parametro
eval_filtered_gradient: True candidato, False es la 107
tal cual desde los mismos bytes.

Medido en la ronda 128 (4020 pruebas, protocolo 86-97;
puerta 77 repetida): encender solo en el heredero cobra
la misma vida que toda la vida. Base107 y pieza_apagada
desde los mismos bytes reproducen la 107 cifra a cifra
(88,3 %, aptitud 13,72, valor200 -9,68, nivel 4 96,60,
bytes 3005/3008). El candidato (313,13 bonus anulados en
bayas) sobrevive 70,0 % (puerta 90 %), como la 126,
come 30,62 con 22,50 dolores, aptitud 20,62 sobre el
gradiente solo (-4,77). Herencia: valor200 -5,28 frente
a -5,62 del fresh si pasa y dolores200 6,47 frente a
7,82 si, pero comidas200 7,65 frente a 10,02 no: la
guarda cae, no pasa entera. Sin clase 56,7 % y -40,03,
clase revuelta 71,7 % y -16,35: identidad sigue causa.
Invertido no cruza entero (85,0 %, aptitud 10,00).
Nivel 4 91,63 (puerta 100), nivel 5 92,30, dolores
0,60/1,02, aptitud 4+5 280,70 frente a 285,29. La 77
entera (0,934, azar 3,381, bytes 924, edicion 100 %/0,
vueltas 0,458/0,186). Veredicto negativo: supervivencia,
herencia entera, nivel 4 e invertido no cruzan; bytes y
la 77 si. Filtrar el gradiente queda agotado en sus tres
formas (ancho toda la vida 70,0 %, seguro 88,3 % inerte,
ancho solo heredero 70,0 %): el cobro no era del mapa
entrenado filtrando, es del filtro al elegir. Siguiente:
salir a otro frente.
"""

from __future__ import annotations

from engine.nano_filtered_gradient import (
    FilteredGradientFitnessStoreOrganism,
    FilteredGradientIdentityStoreOrganism)


class EvalFilteredGradientMixin:
    """Padre 107 apagado; heredero filtra el gradiente."""

    def __init__(self, *args,
                 eval_filtered_gradient: bool = True, **kwargs):
        kwargs.pop("filtered_gradient", None)
        super().__init__(*args, filtered_gradient=False,
                         **kwargs)
        self.eval_filtered_gradient = eval_filtered_gradient

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   eval_filtered_gradient: bool = True,
                   **kwargs):
        """Un recien nacido que enciende la pieza al nacer."""
        kwargs.pop("filtered_gradient", None)
        heir = super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            filtered_gradient=eval_filtered_gradient, **kwargs)
        heir.eval_filtered_gradient = eval_filtered_gradient
        heir.filtered_gradient = eval_filtered_gradient
        return heir


class EvalFilteredGradientIdentityStoreOrganism(
        EvalFilteredGradientMixin,
        FilteredGradientIdentityStoreOrganism):
    """Bayas 107; solo el heredero filtra el gradiente."""


class EvalFilteredGradientFitnessStoreOrganism(
        EvalFilteredGradientMixin,
        FilteredGradientFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

"""Filtrar el gradiente solo ante dolor seguro (ronda 127).

Una frase: lo que acaba de pasar empuja, salvo hacia lo
que el almacen anuncia que duele casi seguro.

La 126 anulo el bonus del gradiente siempre que el
almacen anunciaba mas probabilidad de doler que de
comer: compro aptitud 21,15 y cobro vida, supervivencia
70,0 % frente a 88,3 % de la base107 reproducida. Su
diagnostico: anunciar doler mas que comer es lo normal
lejos de la baya, donde comer o doler en este latido son
ambos improbables, y anular el empuje ahi deja al
organismo sin quien lo mueva; muere evitando.

La pieza, sobre el organismo de la 107 sin tocar clases
anteriores y reutilizando el anuncio de la 126, cambia
una sola cosa: el bonus del gradiente de una accion se
anula solo cuando el almacen anuncia para esa accion, en
el contexto de siempre (ultimos dos simbolos mas la
accion), doler es al menos el 80 % entre los desenlaces
decisivos anunciados, P(doler) / (P(comer) + P(doler))
>= 0,8. La primera definicion, P(doler) > 1/2, resulto
inerte al escribir los tests: el sentido lleva direccion
y clase pero no distancia, asi que mover hacia la baya
anuncia doler con probabilidad baja incluso junto a la
venenosa (maximo ~0,23 en los contextos sondeados, sin
medir ningun brazo de la puerta); enmienda declarada en
round127/PLAN.md antes de medir la demo. Lejos de la
baya el empuje pasa entero como en la 107; donde el
almacen anuncia doler con la precision que el propio
almacen exige a una regla, el empuje se anula. Sin
constantes nuevas: 0,8 es el umbral de precision de las
reglas desde la 69. Actua toda la
vida, entrenamiento y evaluacion; bonus anulados
contados como dosis, estado vivo no serializado.
Parametro certain_filtered_gradient: True candidato,
False es la 107 tal cual.

Medido en la ronda 127 (4020 pruebas, protocolo 86-97;
puerta 77 repetida): el filtro seguro es casi inerte en
el heredero y no compra vida. Base107 apagada reproduce
la 107 cifra a cifra (88,3 %, aptitud 13,72, valor200
-9,68, nivel 4 96,60, bytes 3005/3008). El candidato
anula solo 0,25 bonus en bayas (la 126 anulaba 366,95):
con el almacen maduro, doler al 80 % entre decisivos
casi nunca se anuncia. Sobrevive 88,3 % (puerta 90 %),
come 51,70 con 41,17 dolores, aptitud 13,53 sobre el
gradiente solo (-4,77) y bajo base107. Herencia no pasa
y empeora frente a base107 (valor200 -9,95 frente a
-4,12 del fresh con la pieza, que anula 169,85 bonus
con el almacen joven; dolores200 10,87 frente a 6,50;
comidas200 11,78 frente a 8,88 si pasa). Pieza_apagada
86,7 % y 12,52. Sin clase 60,0 % y -38,87, clase
revuelta 71,7 % y -29,80: la identidad sigue siendo la
causa. El invertido no cruza entero (83,3 %, aptitud
-3,15). Nivel 4 96,73 (puerta 100), nivel 5 94,77,
dolores 1,78/1,18, aptitud 4+5 285,57 frente a 285,29
de base107: en niveles, donde la dosis es 47,37/32,07,
ayuda un poco. Bytes 3005/3008 y la 77 entera (0,934,
azar 3,381, bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Veredicto negativo bajo la puerta
pre-declarada: supervivencia, herencia, nivel 4 e
invertido no cruzan; bytes y la 77 si. Entre el filtro
ancho de la 126, que mata evitando, y el seguro, que en
el heredero casi nunca dispara, no queda umbral honesto
que buscar sin ajustar a mano. Siguiente: la pieza de la
126 solo en el heredero sobre el almacen de la 107, o
salir a otro frente.
"""

from __future__ import annotations

from engine.nano_filtered_gradient import (
    FilteredGradientFitnessStoreOrganism,
    FilteredGradientIdentityStoreOrganism,
    FilteredGradientMixin)


class CertainFilteredGradientMixin(FilteredGradientMixin):
    """El bonus no empuja hacia el dolor casi seguro."""

    def __init__(self, *args,
                 certain_filtered_gradient: bool = True,
                 **kwargs):
        kwargs.pop("filtered_gradient", None)
        super().__init__(*args, filtered_gradient=False,
                         **kwargs)
        self.certain_filtered_gradient = (
            certain_filtered_gradient)

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   certain_filtered_gradient: bool = True,
                   **kwargs):
        """Un recien nacido que hereda almacen y duda."""
        kwargs.pop("filtered_gradient", None)
        heir = super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            filtered_gradient=False, **kwargs)
        heir.certain_filtered_gradient = (
            certain_filtered_gradient)
        return heir

    def _gradient_bonus(self, action: int,
                        harm_dir: int) -> float:
        bonus = super(FilteredGradientMixin,
                      self)._gradient_bonus(action, harm_dir)
        if not self.certain_filtered_gradient or bonus <= 0:
            return bonus
        eat, hurt = self.announced_eat_hurt(action)
        if eat + hurt > 0 and hurt / (eat + hurt) >= 0.8:
            self.gradient_filtered += 1
            return 0.0
        return bonus


class CertainFilteredGradientIdentityStoreOrganism(
        CertainFilteredGradientMixin,
        FilteredGradientIdentityStoreOrganism):
    """Bayas 107 con el filtro solo ante dolor seguro."""


class CertainFilteredGradientFitnessStoreOrganism(
        CertainFilteredGradientMixin,
        FilteredGradientFitnessStoreOrganism):
    """El mismo filtro sin clase: atribucion sin_clase."""

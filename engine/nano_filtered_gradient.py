"""El gradiente filtrado por la memoria (ronda 126).

Una frase: lo que acaba de pasar empuja, salvo hacia lo
que el almacen anuncia que duele mas que alimenta.

Refrescar la mirada al evento quedo agotado en sus dos
formas (124 toda la vida 73,3 %, 125 solo heredero
83,3 %, frente a 88,3 % de la base107). Otro frente:
quien empuja al elegir. Desde la 80 el gradiente de un
paso suma su peso (0,1 a 0,3 segun la duda de direccion,
83) a repetir si se acerco, girar si se alejo y huir del
peligro: empuja hacia la baya mas cercana sin mirar su
clase, porque el gradiente no tiene memoria. En bayas
eso es empujar tambien hacia la venenosa cuando acercarse
a ella fue lo ultimo que paso, y el almacen, que si
recuerda la clase, tiene que ganar contra ese empuje en
cada latido.

La pieza, sobre el organismo de la 107 sin tocar clases
anteriores, cambia una sola cosa: el bonus del gradiente
de una accion se anula cuando el almacen anuncia para
esa accion, en el contexto de siempre (ultimos dos
simbolos mas la accion), mas probabilidad de doler que
de comer. Si anuncia comer al menos tanto como doler, el
bonus pasa entero, como hasta ahora. Sin constantes
nuevas: la comparacion es entre las dos probabilidades
anunciadas, sin umbral. Actua toda la vida, entrenamiento
y evaluacion; bonus anulados contados como dosis, estado
vivo no serializado. Parametro filtered_gradient: True
candidato, False es la 107 tal cual.

Medido en la ronda 126 (4020 pruebas, protocolo 86-97;
puerta 77 repetida): filtrar el empuje compra aptitud y
cobra vida. Base107 apagada reproduce la 107 cifra a
cifra (88,3 %, aptitud 13,72, valor200 -9,68, nivel 4
96,60, bytes 3005/3008). El candidato (366,95 bonus
anulados en bayas) sobrevive 70,0 % (puerta 90 %), come
28,62 con 21,23 dolores, aptitud 21,15 sobre el
gradiente solo (-4,77) y sobre base107: duele la mitad
y come la mitad, y muere evitando. Herencia mejora
mucho y no pasa (valor200 -4,65 frente a -3,05 del
fresh con la pieza; dolores200 5,70 frente a 5,20;
comidas200 6,75 frente a 7,35). Pieza_apagada sobre los
bytes del candidato sobrevive 80,0 % con aptitud 10,75:
el cobro viene del filtro al evaluar y del mapa
entrenado filtrando. Sin clase 50,0 % y -38,02, clase
revuelta 83,3 % y -11,02: la identidad sigue siendo la
causa. El invertido no cruza entero (76,7 %, aptitud
17,07). Nivel 4 91,72 (puerta 100), nivel 5 92,40,
dolores 0,78/1,25, aptitud 4+5 280,05 frente a 285,29
de base107. Bytes 3006/3008 y la 77 entera (0,934, azar
3,381, bytes 924, edicion 100 %/0, vueltas
0,458/0,186). Veredicto negativo bajo la puerta
pre-declarada: supervivencia, herencia, nivel 4 e
invertido no cruzan; bytes y la 77 si. El empuje del
gradiente hacia la baya cercana, tambien la venenosa,
compraba vida: anunciar doler mas que comer es lo
normal lejos de la baya, y anular el empuje ahi deja al
organismo sin quien lo mueva. Siguiente: la pieza solo
en el heredero sobre el almacen de la 107, o el filtro
solo cuando el dolor anunciado es seguro, o salir a
otro frente.
"""

from __future__ import annotations

from engine.nano_relation_organism import (
    RelationFitnessStoreOrganism,
    RelationIdentityStoreOrganism)


class FilteredGradientMixin:
    """El bonus del gradiente no empuja hacia el dolor."""

    def __init__(self, *args, filtered_gradient: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.filtered_gradient = filtered_gradient
        self.gradient_filtered = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   filtered_gradient: bool = True, **kwargs):
        """Un recien nacido que hereda almacen y duda."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            filtered_gradient=filtered_gradient, **kwargs)

    def announced_eat_hurt(self, action: int) -> tuple:
        """(P(comer), P(doler)) anunciadas para la accion."""
        context = tuple(self.store.history[-2:]
                        + [self.action_base + action + 1])
        dist = self.store.predict(context)
        return (dist[self.outcome_base],
                dist[self.outcome_base + 1])

    def _gradient_bonus(self, action: int,
                        harm_dir: int) -> float:
        bonus = super()._gradient_bonus(action, harm_dir)
        if not self.filtered_gradient or bonus <= 0:
            return bonus
        eat, hurt = self.announced_eat_hurt(action)
        if hurt > eat:
            self.gradient_filtered += 1
            return 0.0
        return bonus


class FilteredGradientIdentityStoreOrganism(
        FilteredGradientMixin, RelationIdentityStoreOrganism):
    """Bayas 107 con el gradiente filtrado por la memoria."""


class FilteredGradientFitnessStoreOrganism(
        FilteredGradientMixin, RelationFitnessStoreOrganism):
    """El mismo filtro sin clase: atribucion sin_clase."""

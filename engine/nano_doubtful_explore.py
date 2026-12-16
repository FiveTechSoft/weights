"""Explorar segun la duda, ni a ciegas ni nunca (ronda 118).

Una frase: el seguro de los dados se paga cuando el
mundo desmiente el mapa, no cuando lo confirma.

La 117 midio los dos extremos en bayas: dados a ciegas
(epsilon 0,02 siempre, base107 supervivencia 88,3 %,
valor200 -9,68, nivel 4 96,60) y nunca dados (epsilon
0, supervivencia 85,0 % pero valor200 -8,25, nivel 4
97,92 y aptitud 14,53; invertido 86,7 % sin cruzar).
Los dados eran un seguro contra quedarse en el rodeo
anunciado, pagado tambien cuando el mapa anunciaba
bien. La duda ya existe en el organismo y ya se hereda:
la sorpresa de direccion sostenida de la 83, en [0, 1],
que sube cuando lo anunciado deja de cumplirse y baja
cuando el mundo confirma el mapa, con su byte en la
envoltura desde la 84.

Pieza sin tocar clases anteriores, sin op nuevo y sin
constantes nuevas, declarada antes de medir en
round118/PLAN.md: entrenar y guardar es la 107 byte a
byte (padre epsilon 0,1 a ciegas); al reconstruir
desde esos bytes, y solo entonces, el epsilon del
heredero en cada latido es el epsilon de siempre
(0,02, el techo) por la sorpresa de direccion
sostenida recortada a [0, 1]. Quien no nace de bytes
conserva su epsilon fijo: el fresh evalua con 0,02 a
ciegas como en la 107, porque sin mapa si necesita
explorar. Seguir aprendiendo no cambia y el epsilon
medio efectivo es estado vivo, no se serializa.
Parametro doubtful_explore: True candidato, False es
la 107 tal cual desde los mismos bytes (la pieza
apagada en el mismo almacen).

Medido en la ronda 118 (4260 pruebas, protocolo 86-97;
puerta 77 repetida): el seguro concentrado compra una
semilla y no la puerta. Base107 y pieza_apagada desde
los mismos bytes reproducen la 107 cifra a cifra
(88,3 %, aptitud 13,72, valor200 -9,68, nivel 4 96,60,
bytes 3005/3008) y sin_dados reproduce el heredero de
la 117 (85,0 %, aptitud 14,53, valor200 -8,25, nivel 4
97,92). El candidato (epsilon medio efectivo 0,00297
en bayas, unas 3 acciones al azar en 1000 pasos frente
a 20 a ciegas) sobrevive 86,7 % (puerta 90 %), come
50,53 con 40,03 dolores y aptitud 13,80 sobre el
gradiente solo (-4,77); herencia no pasa (valor200
-8,60 frente a -5,62 del fresh, entre base107 y
sin_dados; dolores200 9,80 frente a 7,82; comidas200
11,00 frente a 10,02). Sin clase 50,0 % y -42,58,
clase revuelta 80,0 % y -28,42: la identidad sigue
siendo la causa. El invertido sube a 88,3 % y aptitud
4,18 (epsilon medio 0,00392; sin_dados 86,7 % y 1,72)
pero no cruza entero como base107 (91,7 %). Nivel 4
97,95 (puerta 100), nivel 5 96,05, dolores 1,28/0,87,
aptitud 4+5 289,70 frente a 285,29 de base107 y
290,89 de sin_dados. La 77 entera (0,934, azar 3,381,
bytes 924, edicion 100 %/0, vueltas 0,458/0,186).
Veredicto negativo: supervivencia, herencia, nivel 4
e invertido no cruzan; bytes y la 77 si. Explorar
segun la duda queda entre los dos extremos en todo:
la sorpresa concentra el seguro tras las desmentidas
y compra vida sobre no tirar dados, pero a esta dosis
no compra la que compraban los dados a ciegas.
Siguiente: el ritmo del hambre solo en el heredero
sobre el almacen de la 107, la otra salida de la 117.
"""

from __future__ import annotations

from engine.nano_relation_organism import (
    RelationFitnessStoreOrganism,
    RelationIdentityStoreOrganism)


class DoubtfulExploreMixin:
    """Padre 107 con dados; heredero segun su duda."""

    def __init__(self, *args, doubtful_explore: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.doubtful_explore = doubtful_explore
        self._born_from_bytes = False
        self._base_epsilon = self.epsilon
        self._epsilon_sum = 0.0
        self._epsilon_n = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   doubtful_explore: bool = True, **kwargs):
        """Un recien nacido que explora segun su duda."""
        heir = super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            doubtful_explore=doubtful_explore, **kwargs)
        heir.doubtful_explore = doubtful_explore
        heir._born_from_bytes = True
        heir._base_epsilon = epsilon
        return heir

    @property
    def mean_epsilon(self) -> float:
        """Epsilon efectivo medio en los latidos vividos."""
        if self._epsilon_n == 0:
            return self.epsilon
        return self._epsilon_sum / self._epsilon_n

    def effective_epsilon(self) -> float:
        """El techo de siempre por la duda sostenida."""
        doubt = min(1.0, max(0.0, self.surprise))
        return self._base_epsilon * doubt

    def act(self, sense: tuple) -> int:
        if self.doubtful_explore and self._born_from_bytes:
            self.epsilon = self.effective_epsilon()
            self._epsilon_sum += self.epsilon
            self._epsilon_n += 1
        return super().act(sense)



class DoubtfulExploreIdentityStoreOrganism(
        DoubtfulExploreMixin, RelationIdentityStoreOrganism):
    """Bayas 107; solo el heredero explora segun la duda."""


class DoubtfulExploreFitnessStoreOrganism(
        DoubtfulExploreMixin, RelationFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

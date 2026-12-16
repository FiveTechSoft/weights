"""El heredero no tira los dados (ronda 117).

Una frase: explorar es aprender para quien nace sin
nada; para quien hereda el mapa, tirar los dados es
pisar la venenosa que el mapa ya sabia evitar.

El ritmo del hambre toda la vida fue negativo en la 116
(65,0 %) y dejo dos salidas: el ritmo solo en el
heredero, o salir del hambre a otro frente. Esta ronda
sale del hambre a la exploracion, nunca tocada en la
linea de bayas: el padre entrena con epsilon 0,1 y el
heredero evalua con epsilon 0,02 desde la 78, unas 20
acciones al azar en 1000 pasos elegidas sin mirar lo
sentido ni el mapa heredado. Pieza sin tocar clases
anteriores, sin op nuevo y sin constantes nuevas (0 es
la ausencia de dados): entrenar y guardar es la 107
byte a byte; al reconstruir desde esos bytes, y solo
entonces, el heredero nace con epsilon 0 y elige
siempre por su valor, con los empates al azar como
siempre. Quien no nace de bytes conserva su epsilon:
el fresh evalua con 0,02 como en la 107, porque sin
mapa si necesita explorar. Seguir aprendiendo no
cambia: el almacen observa cada latido igual.
Parametro quiet_heir: True candidato, False es la 107
tal cual desde los mismos bytes (la pieza apagada en
el mismo almacen).

Medido en la ronda 117 (4080 pruebas, protocolo 86-97;
puerta 77 repetida): no tirar los dados compra aptitud
y cobra vida. Base107 y pieza_apagada desde los mismos
bytes reproducen la 107 cifra a cifra (88,3 %, aptitud
13,72, valor200 -9,68, nivel 4 96,60, bytes
3005/3008). El candidato sobrevive 85,0 % (puerta
90 %), come 50,57 con 39,27 dolores y aptitud 14,53
sobre el gradiente solo (-4,77); herencia no pasa
(valor200 -8,25 frente a -5,62 del fresh, mejora el
-9,68 de base107; dolores200 9,72 frente a 7,82;
comidas200 11,18 frente a 10,02). Sin clase 58,3 % y
-38,48, clase revuelta 66,7 % y -30,98: la identidad
sigue siendo la causa. El invertido deja de cruzar
entero (86,7 %, aptitud 1,72). Nivel 4 sube a 97,92
(puerta 100), nivel 5 96,67, dolores 1,25/0,60,
aptitud 4+5 290,89 frente a 285,29 de base107: en
niveles no tirar dados ayuda entero. La 77 entera
(0,934, azar 3,381, bytes 924, edicion 100 %/0,
vueltas 0,458/0,186). Veredicto negativo:
supervivencia, herencia, nivel 4 e invertido no
cruzan; bytes y la 77 si. Los dados eran un seguro:
sin ellos el heredero duele menos pronto y vale mas,
pero se queda en el rodeo que el mapa anuncia y muere
mas en bayas y en el invertido, el riesgo declarado.
Siguiente: explorar segun la duda, ni a ciegas ni
nunca, o el ritmo del hambre solo en el heredero.
"""

from __future__ import annotations

from engine.nano_relation_organism import (
    RelationFitnessStoreOrganism,
    RelationIdentityStoreOrganism)


class QuietHeirMixin:
    """Padre 107 con dados; heredero sin tirarlos."""

    def __init__(self, *args, quiet_heir: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.quiet_heir = quiet_heir

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   quiet_heir: bool = True, **kwargs):
        """Un recien nacido que no explora al azar."""
        heir = super().from_bytes(
            data, seed=seed,
            epsilon=0.0 if quiet_heir else epsilon,
            learn=learn, quiet_heir=quiet_heir, **kwargs)
        heir.quiet_heir = quiet_heir
        return heir


class QuietHeirIdentityStoreOrganism(
        QuietHeirMixin, RelationIdentityStoreOrganism):
    """Bayas 107; solo el heredero deja de tirar dados."""


class QuietHeirFitnessStoreOrganism(
        QuietHeirMixin, RelationFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

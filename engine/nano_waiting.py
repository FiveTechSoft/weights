"""Esperar tambien cuesta segun el hambre (ronda 90).

Una frase: saciado esperar no cuesta; hambriento, quedarse
quieto deja de ganar por anunciar nada.

La 89 dejo medido que rebajar el precio del dolor con el
hambre compra vida y aptitud en bayas (supervivencia
53,3 %, aptitud 6,22 frente a -4,77 del gradiente solo)
pero no la vida entera ni heredada sin dolor. La pieza que
dejo pedida: que esperar tambien cueste segun el hambre, o
mirar mas alla de un paso. Se elige la mas simple.

La pieza, sobre el organismo de la 89 sin tocar clases
65-89, conserva entera la rebaja del dolor y cambia una
sola cosa mas al elegir: quedarse quieto resta
hambre * 0,3 al valor de la accion, la escala de alivio de
la huella de la 65 y del empuje de la 87, sin constantes
nuevas. Declarado con honestidad: en valor relativo entre
acciones equivale a sumar hambre * 0,3 a moverse, la forma
de la 87; lo nuevo es combinarlo con la rebaja del dolor
de la 89, que la 87 no tenia y la 89 apago expresamente.
El hambre es estado vivo y no se serializa; la
serializacion es la de la 86-89. Todo lo demas es la 89:
clase en el sentido, sorpresa de direccion, peso del
gradiente segun la duda, almacen de la 77 y byte de duda
heredado.

Atribuciones declaradas: base89 (solo rebaja, entrena
aparte), espera_solo_eval (bytes base89 con la espera),
sin_espera (bytes del candidato sin espera) y sin_clase
(la misma pieza sin guardar la clase).

Medido en la ronda 90 (4080 pruebas, protocolo de la
86-89 sin ablandar el mundo; protocolo de la 77 repetido):
esperar cuesta compra algo de vida pero entrenar con ello
cobra. En bayas el candidato sobrevive 63,3 % (puerta
90 %), come 33,03 con 29,53 dolores y aptitud 5,63, por
encima del gradiente solo (-4,77), de sin_clase (-35,98,
61,40 dolores) y de clase_revuelta (-26,92), pero por
debajo de base89 (53,3 %, aptitud 6,22, reproducida de la
89) y de sin_espera desde los mismos bytes (61,7 %,
aptitud 8,05): la espera al evaluar sobre el almacen
cauteloso de la 89 si compra (espera_solo_eval: 71,7 %,
34,38 comidas, 30,58 dolores, aptitud 9,05, el mejor
brazo heredero), pero vivir entrenando con ella deja un
almacen peor. Herencia completa no pasa (valor200 -6,73
frente a -5,22 del fresh, que ademas gana en aptitud
entera, 22,43), invertido no cruza (70 %, aptitud 0,52
sobre el gradiente), nivel 4 queda en 95,08 comidas
(puerta 100; nivel 5: 95,12, dolores 1,82/1,83,
supervivencia 100 % en ambos) y bytes entrenados 5311
(puerta 4096). No pierde la puerta de la 77 (estructurada
1,024, azar 3,381, bytes 1408, edicion 100 % y 0 dano,
vueltas 0,442/0,181). Veredicto negativo bajo la puerta
pre-declarada: la espera ayuda al actuar sobre lo ya
aprendido con cautela, no al aprender viviendo con ella.
Siguiente pieza que pide: mirar mas alla de un paso
rodeando la venenosa hacia la buena, la otra via de la 89.
"""

from __future__ import annotations

from engine.nano_pain_discount import (
    PainDiscountFitnessStoreOrganism,
    PainDiscountIdentityStoreOrganism)


class WaitingCostMixin:
    """Esperar cuesta hambre * 0,3, ademas de la rebaja 89."""

    def __init__(self, *args, waiting_cost: bool = True,
                 **kwargs):
        # la forma relativa de la 87: moverse suma hambre*0,3
        kwargs.setdefault(
            "hunger_mode", "move" if waiting_cost else "none")
        super().__init__(*args, **kwargs)
        self.waiting_cost = waiting_cost

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   waiting_cost: bool = True, **kwargs):
        """Un recien nacido que hereda almacen y duda."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            waiting_cost=waiting_cost, **kwargs)

    def waiting_price(self) -> float:
        """Cuanto cuesta quedarse quieto con el hambre de ahora."""
        return self.hunger * 0.3 if self.waiting_cost else 0.0


class WaitingIdentityStoreOrganism(
        WaitingCostMixin, PainDiscountIdentityStoreOrganism):
    """Identidad 86 con rebaja 89 y espera que cuesta."""


class WaitingFitnessStoreOrganism(
        WaitingCostMixin, PainDiscountFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

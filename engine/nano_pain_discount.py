"""El precio del dolor cae con el hambre (ronda 89).

Una frase: saciado el dolor duele a precio de aptitud;
hambriento, arriesgar deja de perder contra quedarse quieto.

La 88 dejo medido que amplificar con el hambre el valor
recordado de la clase muere entero en bayas (supervivencia
0 %, aptitud -5,28 frente a -4,77 del gradiente solo), pero
la atribucion dolor_rebaja, desde los mismos bytes y solo al
evaluar, si se movia: supervivencia 60 %, 38,52 comidas,
33,10 dolores, aptitud 2,32. Esta ronda declara esa rebaja
candidato y entrena tambien con ella, midiendo si la vida
que compra se hereda y a que coste en dolores.

La pieza, sobre el organismo de la 87 sin tocar clases
65-88, cambia una sola cosa al elegir: el precio del dolor
en el valor anunciado de cada accion es dolor * (1 - hambre).
Saciado duele a precio de aptitud (-2, la 85); con el hambre
al limite el precio cae a 0 y moverse hacia lo que anuncia
doler ya no pierde contra quedarse anunciando nada, que es
lo que mataba de hambre evitando en la 86. Sin empuje de
hambre, ni a moverse (87) ni segun la clase (88), y sin
constantes nuevas: el 2 es el precio de la 85 y el hambre
vive dentro de la membrana desde la 65, en [0, 1]. El hambre
es estado vivo y no se serializa; la serializacion es la de
la 86-88. Todo lo demas es la 86: clase en el sentido,
sorpresa de direccion, peso del gradiente segun la duda,
almacen de la 77 y byte de duda heredado.

Atribuciones declaradas: rebaja_solo_eval (la atribucion
exacta de la 88: bytes entrenados con la pieza de la 88,
evaluados con la rebaja), base88 (esos bytes como la 88),
sin_rebaja (bytes del candidato sin rebaja, la 86) y
sin_clase (la misma rebaja sin guardar la clase, sobre el
organismo de la 85).

Medido en la ronda 89 (4080 pruebas, protocolo de la 86-88
sin ablandar el mundo; protocolo de la 77 repetido): entrenar
con la rebaja mejora la aptitud de la atribucion pero no
cruza la puerta. En bayas el candidato sobrevive 53,3 %
(puerta 90 %), come 28,25 con 24,35 dolores y aptitud 6,22,
por encima del gradiente solo (-4,77), de sin_clase (-32,37,
54,82 dolores), de clase_revuelta (-26,72) y de
rebaja_solo_eval (supervivencia 60 %, 38,52 comidas, 33,10
dolores, aptitud 2,32, reproducida exacta de la 88): vivir
con la rebaja deja un almacen que duele menos y vale mas,
aunque sobrevive algo menos que evaluar con ella sobre el
almacen cauteloso de la 88. Sin rebaja, desde los mismos
bytes, supervivencia 0 % y aptitud -2,05: la rebaja es la
causa de la vida comprada. Pero la herencia completa no pasa
(valor200 -6,77 frente a -3,28 del fresh; comidas200 1,23x
pero dolores200 7,48 frente a 4,98), el invertido no cruza
(supervivencia 61,7 %, aptitud 3,55 sobre el gradiente),
nivel 4 queda en 96,0 comidas (puerta 100; nivel 5: 94,63,
dolores 2,20/1,82, supervivencia 100 % en ambos) y bytes
entrenados 5289 (puerta 4096). No pierde la puerta de la 77
(estructurada 1,024, azar 3,381, bytes 1408, edicion 100 %,
vueltas 0,442/0,181). Veredicto negativo bajo la puerta
pre-declarada: rebajar el dolor compra vida y aptitud donde
recordar debe pagar, pero no la vida entera ni heredada sin
dolor. Siguiente pieza que pide: que esperar tambien cueste
segun el hambre, o mirar mas alla de un paso rodeando la
venenosa hacia la buena.
"""

from __future__ import annotations

from engine.nano_hunger import (HungryFitnessStoreOrganism,
                                HungryIdentityStoreOrganism)
from engine.nano_organism import OUTCOME_VALUE
from engine.nano_pruned import PrunedRelearnNanoStore
from engine.nano_trust import MAGIC


class PainDiscountMixin:
    """Hambriento, el dolor se rebaja: precio * (1 - hambre)."""

    def __init__(self, *args, pain_discount: bool = True,
                 **kwargs):
        kwargs.setdefault("hunger_mode", "none")
        super().__init__(*args, **kwargs)
        self.pain_discount = pain_discount

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   pain_discount: bool = True, **kwargs):
        """Un recien nacido que hereda almacen y duda, con hambre."""
        assert data[:4] == MAGIC, "no es un organismo con confianza"
        assert len(data) > 8, "faltan los bytes de la herencia"
        org = cls(seed=seed, epsilon=epsilon, learn=learn,
                  pain_discount=pain_discount,
                  store=PrunedRelearnNanoStore.from_bytes(data[7:-1]),
                  **kwargs)
        org.surprise = data[-1] / 255.0
        return org

    def effective_pain_price(self) -> float:
        """Precio del dolor al elegir, segun el hambre de ahora."""
        if not self.pain_discount:
            return self.pain_value
        return self.pain_value * (1.0 - self.hunger)

    def _action_value(self, action: int) -> float:
        if not self.pain_discount:
            return super()._action_value(action)
        context = tuple(self.store.history[-2:]
                        + [self.action_base + action + 1])
        dist = self.store.predict(context)
        values = (OUTCOME_VALUE[0],
                  -self.effective_pain_price()) \
            + OUTCOME_VALUE[2:]
        return sum(dist[self.outcome_base + i] * value
                   for i, value in enumerate(values))


class PainDiscountIdentityStoreOrganism(
        PainDiscountMixin, HungryIdentityStoreOrganism):
    """Identidad 86 con el precio del dolor cayendo con el hambre."""


class PainDiscountFitnessStoreOrganism(
        PainDiscountMixin, HungryFitnessStoreOrganism):
    """La misma rebaja sin clase: atribucion sin_clase."""

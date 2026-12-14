"""Heredar tambien la duda (ronda 84).

Una frase: el recien nacido hereda el almacen y tambien cuanto
desconfiaba su padre, en un byte.

La 83 dejo la sorpresa de direccion cruzando ambos niveles a
la vez (100,1 y 97,1 comidas) y parcial por la herencia
inmediata: 0,92x en comidas de los primeros 200 pasos, aunque
el heredero duele mucho menos que el recien nacido sin nada
(2,90/2,22 frente a 6,93/7,77). El heredero nacia sabiendo el
almacen pero ingenuo sobre si el mundo miente: sorpresa a 0,
peso del gradiente a 0,1, y tardaba latidos en dudar; el
recien nacido sin nada aprende direccion deprisa porque su
almacen vacio deja mandar al gradiente desde el primer paso.
Esta pieza, sobre el DirectionSurpriseStoreOrganism de la 83
sin tocar clases 69-83, cambia una sola cosa: la sorpresa
sostenida del padre al serializar se guarda en 1 byte contado
(0-255, sorpresa en [0, 1]) tras los bytes de la 79, y el
recien nacido empieza con esa duda. Todo lo demas es la 83,
sin constantes nuevas.

Y la herencia se mide completa, declarada antes de medir en
el plan de la ronda: valor = comidas - 2*dolores, la aptitud
con que la ronda 68 valoraba una vida, en los primeros 200
pasos y en la vida entera, con guardas contra ganar
escondiendose (comer al menos 0,9x y no dolerse mas que el
recien nacido sin nada). Contar solo comidas premia comer
deprisa doliendose; el criterio completo no borra el cociente
de comidas del informe, lo completa con su coste.

Medido en la ronda 84 (2640 pruebas, protocolo de la 83 con
direccion y candidato compartiendo entrenamiento y almacen;
protocolo de la 77 repetido): el candidato cruza los dos
niveles como la 83 (nivel 4: 100,1 comidas, 2,90 dolores;
nivel 5: 97,1 comidas, 2,18 dolores), no pierde la puerta de
la 77 (estructurada 1,024, azar 3,381, bytes 1408, edicion
100 %, vueltas 0,442/0,181), bytes entrenados 3202 con el
byte contado, suma 4+5 197,1 frente a 194,2 del gradiente
solo y distingue mundos (sorpresa 0,187 frente a 0,271). La
herencia inmediata completa pasa: valor200 35,27 frente a
25,68 del recien nacido sin nada, con comidas200 0,92x (la
cifra de la 83, visible) y dolores200 1,88 frente a 8,32;
aptitud de vida entera 287,0 frente a 276,6. Veredicto
positivo bajo la puerta pre-declarada, con la atribucion
dicha entera: el byte de duda no aporta, porque direccion 83
contra el mismo criterio completo da valor200 35,30, apenas
por encima del candidato, y la sorpresa sostenida se parte
por la mitad en cada latido, asi que la duda heredada se
olvida en pocos pasos. Lo que cruza la puerta es medir la
herencia completa: heredar ya valia, contando dolores; el
byte queda como pieza inerte medida, no como causa. Y se
declara el limite: el gradiente solo sigue ganando en valor
completo (valor200 38,43, aptitud 294,2, cero dolores); el
almacen aporta comidas sobre el gradiente, no aptitud.
"""

from __future__ import annotations

from engine.nano_direction import DirectionSurpriseStoreOrganism
from engine.nano_pruned import PrunedRelearnNanoStore
from engine.nano_trust import MAGIC


def inheritance_value(meals: float, pains: float) -> float:
    """Lo que vale heredar: comidas menos el doble de dolores.

    La escala de la ronda 68 para valorar una vida (aptitud =
    comidas - 2*dolores + 50 si sobrevive), sin el termino de
    supervivencia, que entra por las clausulas de nivel.
    """
    return meals - 2 * pains


class InheritedDirectionStoreOrganism(DirectionSurpriseStoreOrganism):
    """Direccion 83 que hereda almacen y duda en un byte mas."""

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True):
        """Un recien nacido que hereda el almacen y la duda."""
        assert data[:4] == MAGIC, "no es un organismo con confianza"
        assert len(data) > 8, "faltan los bytes de la herencia"
        org = cls(seed=seed, epsilon=epsilon, learn=learn,
                  store=PrunedRelearnNanoStore.from_bytes(data[7:-1]))
        org.surprise = data[-1] / 255.0
        return org

    def to_bytes(self) -> bytes:
        """Lo aprendido y la duda, guardados para el que venga."""
        doubt = bytes([round(255 * min(1.0, max(0.0, self.surprise)))])
        return super().to_bytes() + doubt

"""El bit de la epoca viaja en los bytes (ronda 132).

Una frase: el heredero nace sabiendo el bit de la ultima
epoca vivida por el padre, en vez de nacer a cero y pagar
en sus primeros latidos lo que el padre ya evito viviendo.

La 131 reinicio el conteo propio cuando un desenlace
decisivo contradice el signo y compro la supervivencia
entera: 100 % (puerta 90 %), 119,62 comidas, 1,28
dolores, aptitud 167,05, nivel 4 113,12 (puerta 100),
invertido 100 %, bytes 2983/3008 y la 77 entera. El alias
al contar quedo resuelto en el entrenamiento (share
[+1, -1] tras bayas con signos 60/60 y al cerrar,
entrenar duele 14,10 frente a 188,13 de la 130). Pero la
herencia sigue cayendo por una sola guarda: valor200
20,95 frente a 17,68 del fresh y comidas200 23,38 frente
a 19,68 pasan, dolores200 1,217 frente a 1,000 no pasa,
peor que la 130 (1,033). Lo que el padre evita viviendo,
el heredero lo paga en sus primeros 200 latidos: nace con
los conteos a cero y el almacen limpio avisa menos.

La pieza, sobre la 131 sin tocar clases anteriores, sin
op nuevo y sin constantes nuevas, es la primera salida
que la propia 131 pidio: el conteo propio de la epoca
viaja en los bytes. Organismo de la 131 entero y una sola
cosa cambia al guardar y al nacer: al serializar, tras
los bytes de la 131 (cabecera, almacen y byte de duda) se
anaden 4 bytes contados, los conteos propios decisivos
por clase [comidas0, dolores0, comidas1, dolores1], cada
uno capado a 255, que es lo que cabe en un byte; al nacer
de bytes, el heredero separa esos 4 bytes y siembra su
conteo propio con ellos. No reintroduce el alias de la
129: el bit que viaja no se reconstruye de filas donde el
segundo hueco cambiaba de significado, es el conteo
propio por epocas de la 131, donde cada cambio de
significado ya reinicio la epoca; lo que viaja es la
ultima epoca vivida, no la mezcla de todas. Todo lo demas
es la 131: share de los conteos propios, 0,3*share hacia
lo sentido y resta alejandose al elegir, reinicio de
epoca si un desenlace propio contradice el signo (tambien
corrige un bit heredado si el mundo cambio), sin clase
inerte (conteos siempre a cero, sufijo de ceros),
congelado no anota ni reinicia, fresh sin bytes nace a
cero como la 131. Parametro epoch_bit_travels: True
candidato, False es la 131 tal cual (ni sufijo al guardar
ni siembra al nacer, bytes identicos a la 131);
epoch_kind_bit=False sigue siendo la 130,
own_kind_bit=False la 129 y kind_bit=False la 107. El
formato con sufijo es el de esta clase: leer bytes de la
131 exige epoch_bit_travels=False. Riesgos declarados
antes de medir: el bit heredado es el de la ultima epoca
del padre, y si el mundo del heredero lee otro
significado en el segundo hueco (nivel 4/5 leen "cerca"
como clase) nacer con share [+1, -1] puede cobrar ahi
desde el primer latido; en clase revuelta el heredero
nace evitando la clase buena hasta que un desenlace
contradictorio reinicie la epoca.

Medido en la ronda 132 (4560 pruebas, protocolo 86-97;
puerta 77 repetida): el heredero que nace sabiendo cruza
la puerta entera por primera vez en esta linea. Base131
apagada reproduce la 131 cifra a cifra (100 %, aptitud
167,05, valor200 20,95, dolores200 1,217, nivel 4
113,12, bytes 2983/3008) y base107 la 107 (88,3 %,
13,72, -9,68, 96,60, 3005/3008); el entrenamiento del
candidato es identico al de base131 (541,00 comidas,
14,10 dolores, 3,73 muertes), como se declaro: el viaje
solo actua al guardar y al nacer. El candidato (1000,00
aplicaciones en bayas, conteos que viajan [255, 0, 0,
1,98], heredero nace con share [+1, -1] y signos
correctos 60/60) sobrevive 100 % (puerta 90 %), come
120,05 con 0,38 dolores y aptitud 169,28 sobre el
gradiente solo (-4,77) y sobre el fresh con la pieza
(86,7 %, 102,57, 1,02, 143,87, identico a la 131);
pieza_apagada desde sus bytes cae a 80,0 % y 1,20, con
dolores200 15,88, identica a la 131: la regla es causa
de la vida comprada. Herencia entera: valor200 23,20
frente a 17,68 del fresh, comidas200 23,90 frente a
19,68 y dolores200 0,350 frente a 1,000, la guarda que
caia desde la 130 (1,033) y se alejaba en la 131
(1,217) cruza con margen. Nivel 4 cruza entero con
107,53 comidas (puerta 100), 1,80 dolores, supervivencia
100 %, aunque cobra frente a base131 (113,12): el riesgo
declarado se cumple ahi, nacer leyendo "cerca" como
clase venenosa cuesta comidas donde el segundo hueco
significa otra cosa. Invertido cruza entero y mejora:
100 %, 120,47 comidas, 0,03 dolores, aptitud 170,40.
Bytes 2987/3012 (la 131 mas los 4 contados) y la 77
entera (0,934, azar 3,381, bytes 924, edicion 100 %/0,
vueltas 0,458/0,186). Sin clase 56,7 % y -40,33; clase
revuelta 0,0 % y -1,37, come 1,13: el riesgo declarado.
Nivel 5 sigue caido y cobra mas (32,08 comidas frente a
38,50 base131 y 94,28 base107, supervivencia 96,7 %,
aptitud 4+5 229,78 frente a 246,41 y 285,29): el bit que
viaja es de bayas y en niveles manda donde no debe.
Veredicto positivo bajo la puerta pre-declarada:
supervivencia, herencia entera con sus dos guardas,
nivel 4, bytes, invertido y la 77 cruzan. Lo que el
padre evito viviendo ya no lo paga el heredero: nace
sabiendo. Siguiente pieza que pide: separar el
significado del segundo hueco por mundo sentido, para
que el bit que viaja no cobre en los niveles donde
"cerca" no es clase, o subir el mundo para obligar a
componer.
"""

from __future__ import annotations

from engine.nano_epoch_kind_bit import (
    EpochKindBitFitnessStoreOrganism,
    EpochKindBitIdentityStoreOrganism)


class TravelingEpochBitMixin:
    """El conteo propio de la epoca viaja en 4 bytes."""

    def __init__(self, *args, epoch_bit_travels: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.epoch_bit_travels = epoch_bit_travels

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   epoch_bit_travels: bool = True, **kwargs):
        """Un recien nacido que hereda tambien el bit."""
        counts = None
        if epoch_bit_travels:
            # los ultimos 4 bytes son el conteo propio del
            # padre, capado a un byte por numero
            counts = data[-4:]
            data = data[:-4]
        org = super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            epoch_bit_travels=epoch_bit_travels, **kwargs)
        if counts is not None:
            org.own_kind_counts = [
                [counts[0], counts[1]],
                [counts[2], counts[3]]]
        return org

    def to_bytes(self) -> bytes:
        """Lo aprendido, la duda y el bit de la epoca."""
        data = super().to_bytes()
        if self.epoch_bit_travels:
            data += bytes(
                min(255, count)
                for pair in self.own_kind_counts
                for count in pair)
        return data


class TravelingEpochBitIdentityStoreOrganism(
        TravelingEpochBitMixin,
        EpochKindBitIdentityStoreOrganism):
    """Bayas 131 con el bit de la epoca en los bytes."""


class TravelingEpochBitFitnessStoreOrganism(
        TravelingEpochBitMixin,
        EpochKindBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

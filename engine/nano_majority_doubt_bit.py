"""La escritura exige mayoria sentida (ronda 147).

Una frase: una celda contradicha puede ser mezcla;
dos celdas distintas contradichas ya son la ley
hablando en dos sitios, y solo entonces se escribe.

La 146 subio el mundo a la deriva y sin salida el
hambre callo la regla: heredero de 10,0 % (base145) a
80,0 %, fresh 70,0 %, puerta 90 %, todo lo demas
cruzando y el invertido exacto en 90,0 % (suite 2608).
La propia 146 pidio que la escritura por contradiccion
exija mayoria sentida (dos contradicciones en celdas
distintas, o cuota que se ablanda en vez de
intercambiarse entera) para no escribir el ruido de la
deriva, con su puerta entera como no-regresion. Humo
previo (20 semillas, solo deriva, sin puerta medida):
escribir ablandando a la mitad, heredero 85 % y fresh
80 %; a la cuarta parte, 85 % y 80 %; exigir dos
contradicciones en celdas distintas, 80 % y 80 %,
frente a base 75 % y 90 % en esas semillas; no escribir
nunca, 70 % y 90 %; tres contradicciones, 70 % y 95 %.
La cadena elige la mayoria de dos celdas distintas
porque distingue ley de ruido sin tocar la magnitud de
la cuota, declarada antes de medir en round147/PLAN.md.

La pieza, sobre la 146 sin tocar clases anteriores,
sin op nuevo, sin constantes nuevas y sin bytes
nuevos: todo es la 146 hasta la primera contradiccion
sentida (142), desenlace decisivo propio en celda
confirmada cuyo signo de cuota anuncia lo contrario.
Esa primera abre la duda y desconfirma las cuatro
celdas como en la 142, y lo no probado manda invertido
como en la 143, pero no escribe: la celda contradicha
queda anotada como pendiente, estado vivo que no
viaja. Si otra celda distinta se contradice estando la
primera pendiente, hay mayoria sentida: lo invertido
se escribe intercambiando [comidas, dolores] en las
cuatro celdas como en la 145, la pendiente se limpia y
lo no probado manda entero con su cuota ya escrita.
Una segunda contradiccion en la misma celda no es
mayoria. Si la duda se cierra sin segunda contradiccion
distinta, la pendiente se limpia: fue ruido o mezcla,
no ley. Tras el cerrojo de peligro manda el bit de
"cerca" (134-137) sin cambio; sin salida el hambre
calla como en la 146. Parametro majority_doubt_bit:
True candidato, False es la 146 tal cual con bytes
identicos. Sin clase inerte, congelado no duda ni
escribe. La dosis se cuenta en primeras contradicciones
pendientes y escrituras por mayoria, estado vivo que
no viaja. Nadie dice que la ley deriva: una celda
puede mentir por mezcla, dos ya son mayoria. Riesgos
declarados antes de medir: en ley que cambia de golpe
esperar a la segunda celda retrasa la escritura y
puede cobrar donde la 146 cruzaba en 96,7 %; en deriva
la segunda distinta puede seguir siendo ruido o no
llegar nunca y guiar invertido sin que los signos
viajen; entrenando, la contradiccion de fase puede no
escribir a la primera y cambiar el almacen que viaja,
con nivel 5 en 90,42 e invertido exacto en 90,0 %;
clase revuelta puede reunir dos contradicciones sobre
azar y escribir azar.

Medido (demo round147, 6600 pruebas, puerta 77
repetida): base146 apagada reproduce la 146 cifra a
cifra (bayas 100 %, 119,97 comidas, 0,13 dolores,
aptitud 169,70, valor200 23,52, nivel 4 108,77, nivel
5 90,42, clase x lado 96,7 % y 84,68 comidas, ley
cambiante 96,7 % y 83,57, dos veces 96,7 % y 83,45,
deriva 80,0 % y 61,77, bytes 3020/3024) y base107 la
107. Entrenando la mayoria cobra: muertes 1,20 frente
a 0,53 base146, comidas 530,15 frente a 541,00, 1,95
primeras contradicciones pendientes y 0,38 escrituras
por mayoria frente a 2,97 escrituras a la primera.
Bayas 100 %, 120,67 comidas, 0,37 dolores, aptitud
169,93, herencia entera (valor200 23,22 frente a
8,05, comidas200 23,78 frente a 11,88, dolores200
0,283 frente a 1,917), nivel 4 108,55, nivel 5
90,75, invertido 100 % (sana desde el 90,0 % exacto
de la 146), bytes 3021/3024, la 77 entera. Clase x
lado heredero 98,3 %, 87,18 comidas, signos 59/60;
fresh 95,0 %, 86,50. Ley cambiante heredero 98,3 %,
86,13 comidas sin escribir nunca (0,98 pendientes,
0 escrituras, signos 0/60 al cerrar: manda invertido
sin que la cuota lo diga, y aun asi vive mas que la
146); fresh 95,0 %, 85,92. Dos veces heredero 98,3 %,
81,83 comidas, 0,98 escrituras por mayoria, signos
59/60; fresh 95,0 %, 81,68. Ley que nace invertida
heredero 93,3 %, fresh 91,7 %. Deriva: heredero
78,3 % (puerta 90 %), 65,40 comidas, 7,70 dolores,
aptitud 89,17, 2,20 pendientes, 0,88 escrituras por
mayoria frente a 2,95 base146, signos 37/60 frente a
48/60; fresh 70,0 %, 64,52 comidas, 8,22 dolores,
signos 31/60; pieza_apagada 25,0 %, sin_clase 25,0 %,
clase_revuelta 15,0 %, gradiente 30,0 %.

Veredicto bajo la puerta pre-declarada: NEGATIVO.
Solo la supervivencia en deriva, heredero y fresh, no
cruza; todo lo demas si, y la mayoria sana lo que la
146 dejo justo (invertido 100 %, nivel 5 90,75, clase
x lado y ley cambiante 98,3 %). Pero esperar mayoria
no compra vida en la deriva: come mas y duele menos
que la 146 y muere una semilla mas; los signos al
cerrar caen a 37/60 porque lo invertido manda sin
escribirse y la segunda celda distinta, cuando llega,
sigue pudiendo ser ruido de la mezcla. La mezcla de
200 latidos no se resuelve contando celdas: hace
falta que el desenlace mismo pese por mayoria, o que
sin salida se pruebe por donde hay comida y no a
ciegas. Siguiente: que la cadena elija entre cuota
que se ablanda al escribir (la otra forma que pidio
la 146), desenlace pesado por la mezcla sentida, o
probar sin salida hacia la comida, con esta puerta
entera como no-regresion.
"""

from __future__ import annotations

from engine.nano_no_exit_bit import (
    NoExitBitFitnessStoreOrganism,
    NoExitBitIdentityStoreOrganism)


class MajorityDoubtBitMixin:
    """Dos celdas contradichas escriben; una solo duda."""

    def __init__(self, *args,
                 majority_doubt_bit: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.majority_doubt_bit = majority_doubt_bit
        # celda de la primera contradiccion, esperando
        # mayoria; estado vivo, no viaja en los bytes
        self.majority_pending = set()
        self.majority_pending_felt = 0
        self.majority_writes = 0

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   majority_doubt_bit: bool = True,
                   **kwargs):
        """Nace sin pendiente: la mayoria se siente viviendo."""
        return super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            majority_doubt_bit=majority_doubt_bit,
            **kwargs)

    def kind_bit_bonus(self, action: int) -> float:
        if not self.majority_doubt_bit \
                or not self.majority_pending:
            return super().kind_bit_bonus(action)
        # pendiente sin escribir: lo no probado manda
        # invertido como en la 143, no con la cuota tal
        # cual como en la 145; sin salida el hambre sigue
        # callando antes, como en la 146
        written = self.written_inversion_bit
        self.written_inversion_bit = False
        try:
            return super().kind_bit_bonus(action)
        finally:
            self.written_inversion_bit = written

    def live_one_step(self, sense: tuple, action: int,
                      ate: bool, hurt: bool,
                      approach: int = 0) -> None:
        if self.majority_doubt_bit \
                and self.contradiction_doubt_bit \
                and self.written_inversion_bit \
                and self._side_active() and self.learn \
                and sense[2] == 0 and sense[0] != 0 \
                and action == sense[0] and (ate or hurt):
            side = 1 if sense[0] > 0 else 0
            kind = 1 if sense[1] else 0
            cell = (side, kind)
            share = self.side_kind_shares()[side][kind]
            if self.side_cell_confirmed[side][kind] and (
                    (share > 0 and hurt)
                    or (share < 0 and ate)):
                if self.majority_pending \
                        and cell not in self.majority_pending:
                    # mayoria sentida: dos celdas distintas
                    # contradichas, lo invertido se escribe
                    # como en la 145
                    self.own_side_counts = [
                        [[pair[1], pair[0]] for pair in row]
                        for row in self.own_side_counts]
                    self.inversion_writes += 1
                    self.majority_writes += 1
                    self.majority_pending = set()
                else:
                    # una sola celda puede ser mezcla: duda
                    # sin escribir, pendiente de mayoria
                    if cell not in self.majority_pending:
                        self.majority_pending_felt += 1
                    self.majority_pending.add(cell)
                # la escritura ya esta hecha o no toca: que
                # la 145 no escriba otra vez en este latido;
                # la duda y la desconfirmacion son de la 142
                self.written_inversion_bit = False
                super().live_one_step(
                    sense, action, ate, hurt, approach)
                self.written_inversion_bit = True
                if not self.contradiction_doubt:
                    self.majority_pending = set()
                return
        super().live_one_step(sense, action, ate, hurt,
                              approach)
        if self.majority_pending \
                and not self.contradiction_doubt:
            # la duda se cerro sin mayoria: fue ruido
            self.majority_pending = set()


class MajorityDoubtBitIdentityStoreOrganism(
        MajorityDoubtBitMixin,
        NoExitBitIdentityStoreOrganism):
    """Bayas 146 con escritura por mayoria sentida."""


class MajorityDoubtBitFitnessStoreOrganism(
        MajorityDoubtBitMixin,
        NoExitBitFitnessStoreOrganism):
    """La misma pieza sin clase: atribucion sin_clase."""

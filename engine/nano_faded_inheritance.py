"""Lo heredado llega atenuado: recuerdo, no certeza (ronda 97).

Una frase: al nacer desde bytes, el soporte heredado se
parte por la mitad, para que la experiencia propia pese
antes.

La 96 fundio "nada" con alejarse y los bytes cruzaron
por fin (3848 frente a puerta 4096), pero la herencia
siguio sin pasar: valor200 -8,90 frente a -5,60 del
fresh, dolores200 10,35 frente a 8,88, con comidas200
casi iguales (11,80 frente a 12,17). El heredero no come
menos: se duele pronto. El fresh, que aprende las bayas
desde cero, duele menos al principio que quien hereda
con certeza entera: lo heredado manda sobre la
experiencia propia de los primeros pasos.

La pieza, sobre el organismo de la 96 sin tocar clases
65-96, conserva entero lo de la 96 (resultado fundido,
clase fundida en direccion cero, poda con peligro,
sorpresa de direccion, gradiente segun duda, rebaja del
dolor, espera que cuesta, mirada imaginada con descuento
0,9, almacen de la 77, byte de duda) y cambia una sola
cosa: como nace el heredero. Al reconstruir desde bytes,
el soporte de cada fila de conteos, las visitas de cada
fila y la confianza de cada regla se parten por la mitad,
una sola vez. Partir por la mitad es la operacion de
decaimiento de siempre (rondas 72-76), sin constantes
nuevas. La distribucion de cada fila no cambia, porque
todo se parte por igual: cambia cuanto manda lo heredado
frente a lo que el recien nacido va viviendo, que ahora
pesa el doble en proporcion y reescribe antes. Las reglas
no se borran ni cambian de simbolo; su confianza se parte
por la mitad y _write_rules la restaura cuando la
evidencia propia la confirma, cada 50 latidos.

Parametro inherit_fade para atribuciones: 2 candidato,
1 es la 96 tal cual desde los mismos bytes, 4 es partir
dos veces. Solo actua en from_bytes: entrenar no cambia.
La serializacion es la de la 86-96 y los bytes que el
heredero guarde despues seran los de su vida.

Medido en la ronda 97 (3840 pruebas, protocolo de la
86-96 sin ablandar el mundo; protocolo de la 77
repetido): atenuar compra algo de vida, no la herencia.
El entrenamiento reproduce la 96 cifra a cifra (bytes
3848, maximo 4046; sin_clase 2499) y base96 desde los
mismos bytes reproduce su evaluacion (bayas 71,7 %,
aptitud 4,30, valor200 -8,90). El candidato sobrevive
75,0 % en bayas (puerta 90 %), come 51,47 con 42,08
dolores y aptitud 4,80, sobre el gradiente solo (-4,77),
sin_clase (-45,92, 70,37 dolores) y clase_revuelta
(-36,87). La dosis fade4 compra mas vida (83,3 %,
aptitud 9,87): atenuar mas ayuda a vivir, pero el dolor
temprano apenas se mueve (dolores200 10,60 candidato,
10,25 fade4, frente a 8,88 del fresh) y la herencia
completa no pasa (valor200 -8,80 frente a -5,60 del
fresh, que gana en aptitud entera con 14,07; comidas200
12,40 frente a 12,17 si pasa). El invertido cruza entero
(93,3 %, aptitud -0,87 sobre el gradiente; sin atenuar
98,3 % y -4,13: atenuar compra aptitud tambien ahi).
Nivel 4 en 97,63 comidas y 1,05 dolores (puerta 100;
base96 97,77 y 0,75; fade4 98,78 y 1,47), nivel 5 en
95,85 y 1,22, supervivencia 100 % en ambos; niveles 4+5
aptitud 288,95 frente a 290,95 de base96. No pierde la
puerta de la 77 (estructurada 1,024, azar 3,381, bytes
1408, edicion 100 % y 0 dano, vueltas 0,442/0,181).
Veredicto negativo bajo la puerta pre-declarada: lo
heredado atenuado vive algo mas, pero el heredero se
sigue doliendo pronto casi igual, asi que el dolor
temprano no viene de cuanto manda el soporte heredado.
Siguiente pieza que pide: que el recien nacido herede
solo las reglas, o que nazca sin la rebaja del dolor
hasta que el mundo lo confirme.
"""

from __future__ import annotations

from engine.nano_merged_outcome import (
    MergedOutcomeFitnessStoreOrganism,
    MergedOutcomeIdentityStoreOrganism)


class FadedInheritanceMixin:
    """Lo heredado llega partido por la mitad al nacer."""

    def __init__(self, *args, inherit_fade: int = 2, **kwargs):
        super().__init__(*args, **kwargs)
        if inherit_fade < 1:
            raise ValueError(
                f"inherit_fade {inherit_fade!r} menor que 1")
        self.inherit_fade = inherit_fade

    @classmethod
    def from_bytes(cls, data: bytes, seed: int = 0,
                   epsilon: float = 0.02, learn: bool = True,
                   inherit_fade: int = 2, **kwargs):
        """Un recien nacido que hereda atenuado."""
        org = super().from_bytes(
            data, seed=seed, epsilon=epsilon, learn=learn,
            inherit_fade=inherit_fade, **kwargs)
        org.fade_inheritance()
        return org

    def fade_inheritance(self) -> None:
        """Parte lo heredado: conteos, visitas y confianza."""
        fade = self.inherit_fade
        if fade == 1:
            return
        store = self.store
        for length in range(store.max_context + 1):
            for ctx, row in store.counts[length].items():
                store.counts[length][ctx] = [
                    round(count / fade) for count in row]
            for ctx, visits in store.visits[length].items():
                store.visits[length][ctx] = round(visits / fade)
        for ctx, conf in store.rule_confidence.items():
            store.rule_confidence[ctx] = conf / fade


class FadedInheritanceIdentityStoreOrganism(
        FadedInheritanceMixin,
        MergedOutcomeIdentityStoreOrganism):
    """Identidad 96 con la herencia atenuada al nacer."""

    keep_kind = True


class FadedInheritanceFitnessStoreOrganism(
        FadedInheritanceMixin,
        MergedOutcomeFitnessStoreOrganism):
    """La misma atenuacion sin clase: atribucion sin_clase."""

    keep_kind = False

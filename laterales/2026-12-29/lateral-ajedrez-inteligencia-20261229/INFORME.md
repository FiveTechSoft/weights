# Ajedrez: adquirir su inteligencia (2026-12-29)

Antonio: «adquiere la inteligencia del ajedrez». Todo con
MCP (`validate_plan` 16/16 en PLAN.md y 16/16 en
PLAN-CORRECCION.md, antes de medir; ronda 187 intacta,
nada encolado, sin push).

## Fácil

El aprendiz no recibe las reglas: vive 4000 ejemplos
equilibrados de movimientos legales e ilegales en un
ajedrez miniatura (8x8, P/N/B/R/Q/K, peón sin doble paso,
enroque, promoción ni captura al paso), con desplazamientos
de hasta 3 casillas, y descubre qué patrón tiene cada pieza:
paso exacto o rayo que se extrapola, salto del caballo,
bloqueo por piezas intermedias, peón que avanza a vacío y
captura en diagonal. Jaque, captura y mate nunca los vive
como etiqueta: los compone desde los patrones.

Principal PARCIAL honesto: legal sellado 99,60% y lejos
(distancia >=4, nunca vivida) 99,51%, pero captura 80,66%,
jaque 79,36% y mate 58,00%. Causa: los patrones con destino
enemigo pasan hambre en la vida —capturar al azar es raro—,
y jaque/mate preguntan justo por atacar a un enemigo.

Retorno y corrección, una sola cosa: compartir el patrón
entre destino vacío y enemigo salvo contradicción vivida
(el peón). Misma vida, mismas semillas, mismo sellado,
puerta sin mover.

## Cifras (medias de 10 semillas, sellado equilibrado)

| Brazo/pregunta | Principal | Corrección |
|---|---:|---:|
| Aprendiz legal sellado (2000) | 99,60% | **100,00%** |
| Lejos, deslizantes distancia >=4 | 99,51% | **100,00%** |
| Captura sellada (1000) | 80,66% | **99,86%** |
| Jaque sellado (1000) | 79,36% | **99,96%** |
| Mate K+Q contra k sellado (400) | 58,00% | **100,00%** |
| Receta dada legal | 100,00% | 100,00% |
| Control revuelto, mismos bytes | 68,99% | 69,19% |
| Tabla memorizada de lo vivido | 50,26% | 50,26% |
| Constante siempre ilegal | 50,00% | 50,00% |

Artefacto que viaja tras la corrección: 40 patrones únicos,
**70,3 bytes** de media (14 bits por patrón declarado).
I = (100,00 − 69,19)/70,3 × 1000 = **438,3**. Alcance base
6 piezas × 64 × 63 = 24.192 preguntas, **344,1
combinaciones/byte**. Veredicto corrección: **POSITIVO 5/5**
con la misma puerta; el revuelto queda cerca del umbral
70% porque muchas piezas comparten direcciones.

## Límite honesto

Miniatura declarada por nosotros: forma de representación
dada (paso/rayo/salto/bloqueo) y valores descubiertos.
No es ajedrez completo ni estrategia: sin enroque, doble
paso, promoción, captura al paso, seguridad del rey propio
en general, valoración de posiciones ni juego contra rival.
Lo adquirido es la organización de las reglas —qué implica
qué— en 70 bytes, no la fuerza de un motor.

Ficheros: PLAN.md, PLAN-CORRECCION.md, experiment.py,
experiment-principal.py, mcp_validate.py/.json,
mcp_validate_correccion.py/.json, results.json,
results-principal.json.

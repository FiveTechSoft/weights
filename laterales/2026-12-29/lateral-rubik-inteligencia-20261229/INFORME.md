# Rubik inteligencia — informe (2026-12-29)

**POSITIVO 5/5, todo con MCP** (`validate_plan` 17/17 antes de
medir, más `server_info` y `round_status` de solo lectura;
ronda 187 intacta, nada encolado, sin push).

Fácil: el aprendiz no conoce la geometría del cubo. Solo
vive 900 transiciones de colores —estado, giro, estado
resultante— en un 2x2 y anota qué posición origen explica
siempre cada pegatina destino. Las 72 posiciones (3 giros
U/R/F × 24) quedan identificadas de forma única en las 10
semillas. Los inversos U'/R'/F' se deducen invirtiendo la
permutación aprendida, sin vivirlos como generadores.

## Cifras (medias de 10 semillas, sellado: 200 mezclas de
10 giros nunca vividas por semilla)

| Brazo | Bytes que viajan | Sellado por pegatina |
|---|---:|---:|
| Aprendiz (3 permutaciones) | 72 | **100,0%** (estado exacto 100,0%) |
| Revuelto (mismos bytes barajados) | 72 | 17,15% |
| Constante (mayoría por posición) | — | 32,71% |
| Tabla que memoriza estados | 14.707 (204×) | 36,23% |

- I = (100,0 − 17,15) / 72 × 1000 = **1150,7**.
- Alcance: 3.674.160 estados del 2x2 / 72 B =
  **51.030 combinaciones/byte**.
- Vida: 900 transiciones por semilla.

La constante supera el azar de 1/6 porque con solo giros
U/R/F algunas posiciones se mueven poco y su color
mayoritario acierta más; aun así queda muy por debajo de
la puerta (≤65%).

## Límite honesto

La familia se da declarada —cada giro es una permutación
de pegatinas— y los valores se descubren de la propia
vida. Deducir el estado tras una mezcla no es resolver el
cubo ni hallar la secuencia óptima; el 3x3, con
orientación de aristas y esquinas, queda fuera. Siguiente
pieza sin encolar: proponer la familia desde residuos e
invertir para resolver estados sellados en pocos giros.

Ficheros: `PLAN.md` (puerta declarada antes),
`mcp_validate.py`/`mcp_validate.json` (evidencia MCP),
`experiment.py`, `results.json`.

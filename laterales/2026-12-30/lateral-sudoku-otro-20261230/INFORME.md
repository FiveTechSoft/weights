# Sudoku otro camino: deriva fuerte en mundo mayor (2026-12-30)

Antonio el 2026-12-30 13:34 CET: «reintenta otro camino
con sudokus». Retorno y correccion desde el parcial
anterior: proceso entero positivo, deriva diagonal 4x4
debil (dolia 7,1 dirigido, puerta 10). Una sola cosa
cambiada: mundo 6x6 y deriva fuerte, las cajas cambian
de forma de 2x3 a 3x2. Todo con MCP (`validate_plan`
17/17 antes de medir, mas `server_info` y `round_status`;
ronda 187 intacta, nada encolado, sin push).

## Facil

Como el nino, casa-calle-ciudad, pero ahora la calle
cambia de verdad:

1. **Vive anotando la duda.** 12 reglas posibles,
pregunta donde discrepan: duda 12 → 1 en **4 etiquetas**
de media (10 semillas), frente a **49,6** pasivas. Mirar
donde duele ahorra 12 veces la vida.
2. **Elabora la regla verdadera** (filas+columnas+cajas
2x3) en 10/10 semillas.
3. **Hereda sin revivir.** Solo **8 bytes**, cero
etiquetas propias: legalidad **100%** y digitos forzados
**100%** en sellado nunca vivido.
4. **La deriva fuerte duele.** Las cajas pasan a 3x2 y
el heredero congelado cae a **87,75%**: duele **12,25
puntos**, cruzando la clausula que en 4x4 no cruzo.
5. **Corrige solo el peldano rancio.** Preguntando donde
las vecinas de un cambio discrepan, adopta la nueva
forma de caja con **2 etiquetas**, un solo peldano en
10/10, y vuelve a **100% / 100%** en sellado derivado.
Reaprender todo desde cero cuesta 4: aqui corregir si
ahorra vida, al contrario que con la deriva debil.
Sin deriva, **rollback exacto** 10/10: no toca nada.
6. Controles: revuelto mismos bytes **55,4%**, constante
50%. **I = (100 - 55,4) / 8 x 1000 = 5.573.**
Determinismo identico, CPU 172 s (los puzles de solucion
unica 6x6 mandan en el coste).

## Puerta

**POSITIVO 5/5**, medias de 10 semillas:

| Clausula | Umbral | Medido | Cruza |
|---|---|---|---|
| 1 duda 12→1, activa <= 100 y <= 50% pasiva | 4,0 vs 49,6 | si |
| 2 herencia 0 etiquetas, legal/forzado >= 95% | 100 / 100% | si |
| 3 deriva duele >= 10, corregido >= 95/90% | duele 12,25; 100 / 100% | si |
| 4 correccion <= 48, un peldano, rollback 10/10 | 2,0; si; si | si |
| 5 revuelto/constante <= 70%, I, determinismo | 55,4 / 50%; 5.573; identico | si |

Lectura honesta: el otro camino era el bueno. La
clausula que faltaba no era del proceso de aprendizaje
sino de la deriva elegida: cuando el peldano rancio
importa de verdad, el proceso entero —duda, elaboracion,
herencia, correccion de un peldano, rollback— cruza la
puerta completa y corregir ahorra frente a reaprender.

## Limites honestos

Familia de 12 hipotesis declarada: descubre cual, no
inventa las unidades desde cero. El pool de intentos lo
genera el mundo y el activo elige donde mirar, declarado.
Deriva de un solo peldano, aunque fuerte; deriva de dos
peldanos no medida. 6x6, no 9x9. Esto mide aprender la
ley viviendo, no tecnicas humanas de resolucion.
Siguiente pieza sin encolar: proponer las unidades desde
relaciones de conflicto sin familia declarada, y deriva
de dos peldanos corregida por peldanos. Propuesta MCP en
`MCP-PROPUESTA.md`: declarar la fuerza esperada de la
deriva (dolor del congelado) en el plan.

Ficheros: `PLAN.md`, `mcp_validate.py/.json`,
`experiment.py`, `results.json`, `MCP-PROPUESTA.md`.

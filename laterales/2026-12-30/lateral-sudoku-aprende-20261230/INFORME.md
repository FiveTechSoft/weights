# Sudoku aprende: el proceso de aprendizaje (2026-12-30)

Antonio el 2026-12-30 13:28 CET: «intentalo», tras
preguntar como anadir el proceso de aprendizaje al
modelo de Sudoku de ayer. Todo con MCP (`validate_plan`
17/17 antes de medir en plan y dos correcciones, mas
`server_info` y `round_status`; ronda 187 intacta, nada
encolado, sin push).

## Facil

Ayer la receta de 6 bytes deducia sellado, pero aprender
era una foto. Hoy el aprendiz vive el proceso entero,
como el nino: casa, calle, ciudad.

1. **Vive anotando la duda.** Empieza con 8 reglas
posibles en la cabeza. En vez de intentar al azar,
pregunta justo donde sus reglas discrepan: la duda baja
8 → 1 en **4 etiquetas** de media (10 semillas). El
mismo aprendiz pasivo, preguntando al azar del mismo
pool, necesita **45,2**: mirar donde duele la duda
ahorra 11 veces la vida.
2. **Elabora la regla.** La unica regla viva es la
verdadera (filas+columnas+cajas) en 10/10 semillas.
3. **Hereda sin revivir.** El heredero recibe solo
**8 bytes** y cero etiquetas propias: deduce legalidad
**100%** y digitos forzados **100%** en tableros y
puzles sellados nunca vividos.
4. **Corrige solo el peldano rancio.** La ley deriva a
Sudoku X (nacen las diagonales). El heredero pregunta
activamente entre su regla y las vecinas de un bit:
adopta las diagonales con **3,1 etiquetas**, un solo
bit cambiado en 10/10, y vuelve a **100% / 100%** en
sellado X. Si la misma correccion se ofrece sin deriva
(mundo viejo), **rollback exacto**: no toca nada en
10/10 y el sellado sigue 100%.
5. Controles: revuelto mismos bytes 65,0% en sellado
dirigido (cerca del umbral 65, honesto), constante 50%.
**I = (100 - 65,0) / 8 x 1000 = 4.379.** Determinismo
identico, CPU ~8 s.

## Puerta y serie retorno/correccion

Principal PARCIAL 4/5 honesto: todo cruzo menos la
clausula 3, que pedia que la deriva doliera >= 10
puntos al heredero congelado. Con tableros densos dolia
0,6 puntos (99,4% congelado); correccion 1, tableros
ralos, 3,1 puntos (96,9%); correccion 2, sellado
dirigido a celdas diagonales donde el peldano actua,
7,1 puntos (92,9%). La puerta no se movio y la parada
declarada manda parar: **veredicto PARCIAL 4/5**.

La lectura honesta: el proceso de aprendizaje funciona
entero —duda, elaboracion, herencia, correccion de un
peldano y rollback—, pero la deriva diagonal en 4x4 es
debil: casi toda ilegalidad ya la cazan filas, columnas
y cajas, asi que el peldano rancio apenas duele en
sellado general. No es que corregir falle (corregido
100%); es que esta deriva concreta casi no importa en
este mundo pequeno. Dato extra honesto: corregir costo
3,1 etiquetas y reaprender todo desde cero en X costo
3,3, porque mirar donde duda la duda ya es tan barato
que el ahorro de corregir no se ve en etiquetas; lo que
la correccion aporta aqui es no tocar los peldanos
sanos y el rollback, no vida ahorrada.

| Clausula | Umbral | Medido | Cruza |
|---|---|---|---|
| 1 duda 8→1, activa <= 100 y <= 50% pasiva | 4,0 vs 45,2 | si |
| 2 herencia 0 etiquetas, legal/forzado >= 95% | 100 / 100% | si |
| 3 deriva duele >= 10, corregido >= 95/90% | duele 7,1 dirigido; 100 / 100% | no |
| 4 correccion <= 48, un bit, rollback 10/10 | 3,1; si; si | si |
| 5 revuelto/constante <= 65%, I, determinismo | 65,0 / 50%; 4.379; identico | si |

## Limites honestos

Familia de 8 hipotesis declarada: descubre cual, no
inventa las unidades desde cero. El pool de intentos lo
genera el mundo y el activo elige donde mirar,
declarado. Deriva de un solo bit y debil en 4x4; una
deriva que duela de verdad (cajas que cambian de forma,
9x9) queda como siguiente pieza sin encolar, junto a
proponer unidades desde relaciones de conflicto.
Propuesta MCP en `MCP-PROPUESTA.md`: declarar la
cobertura de la sonda sobre el peldano que deriva.

Ficheros: `PLAN.md`, `PLAN-CORRECCION.md`,
`PLAN-CORRECCION2.md`, `mcp_validate*.py/.json`,
`experiment.py`, `results.json`,
`results-principal.json`, `results-correccion.json`,
`MCP-PROPUESTA.md`.

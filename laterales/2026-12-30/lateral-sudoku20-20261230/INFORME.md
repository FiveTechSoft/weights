# Sudoku 20: resolver 20 sudokus distintos (2026-12-30)

Antonio el 2026-12-30 13:47 CET: «ponlo a prueba que
resuelva 20 sudokus distintos». Todo con MCP
(`validate_plan` 17/17 antes de medir, mas `server_info`
y `round_status`; ronda 187 intacta, nada encolado, sin
push). Modelo: el heredero de lateral-sudoku-otro, regla
de **8 bytes** aprendida viviendo (filas+columnas+cajas
2x3 en 6x6), 0 etiquetas propias en esta prueba.

## Facil

**Resuelve los 20, enteros y exactos.** 20 sudokus
sellados distintos (semillas nuevas, 20 puzles y 20
soluciones distintas por hash), cada uno con solucion
unica verificada por oraculo antes de entregarlo, con
solo **9-11 pistas** de 36 celdas (media 10,35). El
modelo recibe solo las pistas y devuelve la rejilla
completa identica a la solucion sellada en **20/20**,
**720/720 celdas**, respetando todas las pistas, en
**0,017 s** en total (maximo 0,0022 s por puzle).
Controles mismos puzles: regla revuelta (cajas 3x2)
**0/20**, constante **0/20**. I = (100 - 0)/8 x 1000 =
**12.500**. Determinismo identico en repeticion completa.

Ejemplo, puzle 1 (11 pistas) y su resolucion:

```
. . 5 . . 4      3 2 5 6 1 4
. 4 . . 2 .      6 4 1 5 2 3
2 . 3 . . .      2 6 3 4 5 1
. . . . . .  ->  5 1 4 3 6 2
1 . . 2 4 .      1 3 6 2 4 5
. . . 1 . 6      4 5 2 1 3 6
```

Los 20 puzles, soluciones y salidas estan en
`results.json`.

## Puerta

**POSITIVO 5/5**:

| Clausula | Umbral | Medido | Cruza |
|---|---|---|---|
| 1 exactos | 20/20, 100% celdas | 20/20, 720/720 | si |
| 2 pistas respetadas | 20/20 | 20/20 | si |
| 3 unica y distintos | 20/20, hashes 20+20 | si | si |
| 4 controles | <= 5/20 | revuelto 0, constante 0 | si |
| 5 I/bytes/tiempo/determinismo | declarado | 12.500 / 8 B / 0,017 s / identico | si |

## Limites honestos

6x6, no 9x9: es el mundo que el modelo aprendio, y la
prueba no le pide otro. Resolver aplica la regla
aprendida como restricciones con busqueda MRV declarada:
la regla es lo aprendido viviendo, la busqueda es el
procedimiento de lectura, sin aprendizaje nuevo ni
etiquetas. La familia de hipotesis al aprender fue
declarada, limite ya conocido. Puzles generados por
nosotros con semilla declarada, no de fuente externa.
Siguiente pieza sin encolar: aprender el mundo 9x9 con
el mismo proceso y resolver 20 sellados 9x9, y puzles
de fuente externa. Propuesta MCP en `MCP-PROPUESTA.md`:
herramienta de sonda sellada con N puzles de solucion
unica verificada.

Ficheros: `PLAN.md`, `mcp_validate.py/.json`,
`experiment.py`, `results.json`, `MCP-PROPUESTA.md`.

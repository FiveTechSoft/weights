# Sudoku para obtener inteligencia (2026-12-29)

Antonio el 2026-12-29 10:31 CET: «sudokus». Todo con MCP
(`validate_plan` 17/17 antes de medir, mas `server_info` y
`round_status` de solo lectura; ronda 187 intacta, nada
encolado, sin push).

## Facil

Sudoku es organizacion pura: cada digito debe convivir
con su fila, su columna y su caja. El aprendiz no conoce
las reglas: vive tableros parciales 4x4, intenta 600
colocaciones al azar y el mundo solo responde legal o
ilegal. De esa vida elige, entre una familia de hipotesis
declarada (solo filas, filas+columnas, con diagonales,
cajas de otra forma...), la unica que reproduce exactos
sus 600 intentos: filas+columnas+cajas 2x2, en 10/10
semillas y unica perfecta en su vida en las 10.

Con esa receta de **6 bytes** deduce tableros nunca
vividos: **legalidad 100%** en preguntas selladas
balanceadas (300 legales y 300 ilegales por semilla) y
**digitos forzados 100%** en 100 puzles sellados por
semilla con solucion unica. La misma receta escalada a
caja 3x3 resuelve **9x9 al 100%** (5 puzles por semilla,
45 celdas quitadas con unicidad verificada): la forma
escala, no hay que reaprenderla.

Controles: los mismos 6 bytes con la geometria barajada
caen a **63,1%** en legalidad —cerca del umbral 65,
honesto: con pocos digitos puestos, casi todo «no choca»
aunque mires las celdas equivocadas— y a **2,7%** en
digitos forzados, porque con unidades barajadas el puzle
casi nunca tiene solucion que entregar. La constante, a
50% y 24,9%. La tabla que memoriza sus 600 intentos
(6.000 bytes, 1.000x el artefacto) cae a **50%** ante lo
no visto: memorizar tableros no deduce, la relacion
fila-columna-caja si.

**I = (100 - 63,1) / 6 x 1000 = 6.153** en la escala de
hoy. Alcance teorico tablero-celda-digito:
5^16 x 16 x 4 = 9,77 x 10^12 combinaciones, 1,63 x 10^12
por byte — cifra teorica declarada: casi ningun tablero
de esos es alcanzable ni valido, no comparable con
alcances enumerados de otras laterales. Vida: 600
intentos por semilla, 37,2% legales; sellado de semillas
distintas y tableros excluidos de lo vivido.

## Puerta (declarada antes en PLAN.md)

| Clausula | Umbral | Medido | Cruza |
|---|---|---|---|
| 1 legalidad sellado | >= 95% | 100% | si |
| 2 digitos forzados 4x4 | >= 95% | 100% | si |
| 3 revuelto y constante | <= 65% | 63,1 / 50% y 2,7 / 24,9% | si |
| 4 tabla memoriza, >= 100x bytes | <= 65% | 50%, 6.000 B | si |
| 5 I, alcance, vida, hipotesis, 9x9 | declarado | arriba | si |

**Veredicto: POSITIVO 5/5**, sin necesidad de retorno y
correccion.

## Limites honestos

La familia de hipotesis se da declarada y los valores se
descubren de la propia vida: no inventa las unidades
desde cero. La vida ensena legalidad local (no chocar),
no unicidad ni tecnicas humanas de resolucion; el 9x9 es
escala de la receta, no vida 9x9. Esto mide deducir la
ley del Sudoku, no jugar rapido. Siguiente pieza sin
encolar: proponer las unidades desde relaciones de
conflicto sin declarar la familia, y vida 9x9 directa
con hambre medida.

Ficheros: `PLAN.md`, `mcp_validate.py` / `mcp_validate.json`,
`experiment.py`, `results.json`.

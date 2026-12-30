# Sudoku grande: 9x9, 12x12 y 16x16 (2026-12-30)

**POSITIVO 5/5 en los tres mundos, todo con MCP**
(`validate_plan` 17/17 antes de medir; ronda 187 intacta,
nada encolado, sin push).

Fácil: el niño que aprendió en 6x6 aprende igual en la
casa grande. En cada mundo nadie le dice la regla: vive
intentos, pregunta donde sus hipótesis discrepan, elabora
la regla verdadera, la hereda en 8 bytes y resuelve los
20 sudokus sellados de ese mundo. Cuando la ley deriva,
corrige un solo peldaño con 2-4 etiquetas y vuelve a 100%;
sin deriva, rollback exacto.

| Mundo | Celdas | Duda activa | Pasiva | Heredero sellado | Puzles exactos | Pistas | Corrección | Dolor deriva | I |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 9x9 | 81 | 4,0 | 90,2 | 100% | **20/20** | 32 | 3,6 | 1,03 | 5516,7 |
| 12x12 | 144 | 4,0 | 54,6 | 100% | **20/20** | 60-61 | 2,0 | 12,80 | 5712,5 |
| 16x16 | 256 | 5,0 | 141,6 | 100% | **20/20** | 110-111 | 2,8 | 12,53 | 5620,8 |

60/60 puzles exactos en total, celdas 100%, solución única
verificada por oráculo (conteo con tope 2) y hashes
distintos 20/20 por mundo, pistas respetadas 20/20.
Elabora la regla verdadera 5/5 semillas por mundo
(familias de 8, 12 y 16 hipótesis), heredero con
0 etiquetas propias y 8 bytes que viajan, legalidad
sellada balanceada 100% en los tres. Deriva de un peldaño
(9x9 a Sudoku X; 12x12 cajas 3x4->4x3; 16x16 cajas
4x4->2x8): congelado 98,97 / 87,20 / 87,47%, corregido
100% con 3,6 / 2,0 / 2,8 etiquetas medias frente a
reaprender 3,8 / 4,0 / 5,0, un solo peldaño 5/5 y
rollback exacto 5/5 por mundo. Controles: revuelto de
legalidad 55,87 / 54,30 / 55,03%, regla equivocada y
constante 0/20 puzles en cada mundo. Determinismo
idéntico en repetición de una semilla por mundo.
CPU total 451,25 s, casi todo en 16x16 (394,41 s:
generar puzles únicos y contar soluciones con tope 2;
resolver+probar unicidad de los 20 de 16x16 sumó
73,67 s, frente a 0,005 s en 9x9 y 0,066 s en 12x12).

Límite honesto: familia de hipótesis declarada, no inventa
primitivas nuevas; puzles generados por nosotros con
semilla declarada, no de fuente externa, y con más pistas
que un puzle humano difícil en 12x12 y 16x16 (60/144 y
110/256); resolver usa propagación de singles + búsqueda
MRV sobre la regla aprendida, no técnicas humanas; la
deriva diagonal de 9x9 duele poco (1,03 puntos), como en
4x4, declarado sin mover la puerta: corregir no falla,
esa deriva apenas importa. Siguiente sin encolar: puzles
9x9 de fuente externa y familia descubierta desde residuos.

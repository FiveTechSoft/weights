# Lateral acción graduada en la semilla (2026-12-27): NEGATIVO

Orden de Antonio: «Usa agentes y exploralo», pieza 3 de 3 en paralelo.
Fuera de la cadena, ronda 187 intacta, sin commit ni push, repo sin
tocar (solo lectura). Puerta declarada en `PLAN.md` antes de medir,
validada con el MCP real por stdio, `validate_plan kind='lateral'`
17/17 (`mcp_validate.json`); propuesta en `MCP-PROPUESTA.md`.
Evidencia: `experiment.py`, `results.json`, `ckpt.json`, `run.log`.
Reloj 694,3 s con Pool(4), dentro del presupuesto declarado
(<30 min); humo de cordura semilla 999 fuera de puerta, sin ajustar
parámetros.

## Hipótesis probada

La posterior de secuencia de hoy (predice el dolor 82,0 % frente a
48,2 % de la celda sin orden) con acción graduada y reversible sobre
la decisión: factor = 1 - 0,3 * post_contraria sobre
`kind_bit_bonus`, entre 1,0 y 0,7, sin rodeo forzado ni reescribir
cuentas. Si vetar cobraba supervivencia y escribir cobraba dolores,
una rebaja proporcional a la duda debía bajar dolores sin cobrar
supervivencia en deriva larga heredero/fresh.

## Base reproducida cifra a cifra

Entrenamiento idéntico: muertes 0,017, comidas 672,03, dolores
35,38, bytes 3021,4 media / 3024 máx. Pieza apagada reproduce la base
186 cifra a cifra 60/60 en bayas y deriva larga. Candidato máx
3041 B. Diagnóstico heredado re-medido en la misma secuencia:
log-loss posterior de secuencia 0,5019 y exactitud 82,24 % frente a
1,5954 y 48,22 % de la celda acumulativa (4.689 desenlaces): la
información nueva sigue ahí.

## Resultados (60 semillas, supervivencia % / comidas / dolores)

| brazo, deriva larga | heredero | fresh | dosis |
|---|---|---|---|
| base 186 | 80,0 / 68,23 / 9,92 | 88,3 / 75,63 / 10,25 | — |
| **candidato graduado** | **75,0 / 62,82 / 11,23** | **88,3 / 74,77 / 10,45** | factor medio 0,760 / 0,863 |
| constante (factor 0,85) | 73,3 / 64,97 / 10,95 | — | factor 0,85 fijo |
| revuelto (celda permutada) | 86,7 / 66,72 / 12,47 | — | factor medio 0,749 |
| ablación veto | 76,7 / 64,48 / 9,50 | — | 16,63 vetos |
| ablación escritura | 81,7 / 62,22 / 15,13 | — | 1,45 escrituras |
| ablación solo olvidar | 76,7 / 66,80 / 11,30 | — | 1,35 olvidos |

No-regresión: bayas heredero 100,0 / 119,50 / 0,47 y nivel 5 idéntico
a la base (91,08 comidas, factor medio 0,992 en ambos: donde no hay
deriva la acción casi no entra). Deriva vieja heredero: supervivencia
sube 88,3 -> 91,7 pero dolores 8,00 -> 9,85 y comidas 74,15 ->
72,68, rompiendo la cláusula de dolores de no-regresión (<= base +
1,0). Bytes 3041 <= 4096. Controles constante y revuelto no cruzan
la cláusula cuello.

## Puerta literal: NEGATIVO

Cláusula cuello invertida en ambos brazos: dolores suben +1,31
heredero (9,92 -> 11,23, pedía <= 8,92) y +0,20 fresh (10,25 ->
10,45, pedía <= 9,25); comidas -5,41 heredero (margen -2,0) y -0,86
fresh; supervivencia heredero -5,0 puntos, fresh igual. Ni PARCIAL:
no baja dolores en ningún brazo. Las ablaciones veto y escritura
reproducen hoy cifra a cifra (76,7/64,48/9,50 y 81,7/62,22/15,13),
así que la envoltura y la posterior son las mismas y lo que cambia
es la acción.

## Dónde se perdió

La dosis no fue pequeña en duración: en deriva larga heredero el
factor medio fue 0,760 con 778,9 pasos decisivos por vida bajo 0,9
de ~879; la posterior contraria se satura y la rebaja «graduada»
se convierte en atenuación casi permanente del bonus, pariente del
constante 0,85 (73,3/64,97/10,95), también malo. El revuelto, con
información permutada, incluso sube supervivencia a 86,7 pagando
12,47 dolores: atenuar el bonus mueve el trueque
dolores/supervivencia/comidas, no lo mejora, y lo mueve igual con
información buena o revuelta. Solo olvidar tampoco paga
(76,7/66,80/11,30). Tercera acción sobre la misma información que
falla de tres maneras: vetar cobra supervivencia, escribir cobra
dolores, graduar el bonus cobra ambas en heredero. Lección medida:
saber el régimen no basta y ninguna acción sobre la decisión o las
cuentas lo ha convertido aún en vida; el cuello no es la dosis, es
que la base ya reprecia ese trueque con sus piezas 184-186 y la capa
solo añade otra mano sobre el mismo mando.

## Límites honestos

Subconjunto de la puerta (bayas, deriva vieja/larga, nivel 5, bytes),
capa fuera del entrenamiento, una sola forma graduada (factor lineal
en post_contraria, dosis máxima 0,3) sin ajustar tras ver la puerta.
No prueba que toda acción graduada falle; prueba que esta, con esta
información, pierde en ambos brazos.

## Siguiente pieza propuesta (sin encolar, la cadena elige)

No llevar la acción graduada sobre el bonus a la cadena. Si la
posterior ha de pagar, que actúe donde la base no tiene mando:
p. ej. sobre qué se hereda (bytes del heredero) o sobre la
exploración (epsilon) según la duda, cada una con la misma puerta
cuello y el diagnóstico prequential como control. Nada encolado.

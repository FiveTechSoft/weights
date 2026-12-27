# Lateral elaboración con información nueva en la semilla (2026-12-27): NEGATIVO

Orden de Antonio: «Lanza las tres en paralelo», pieza 2 de 3. Fuera de
la cadena, ronda 187 intacta, sin commit ni push, repo sin tocar
(solo lectura). Puerta declarada en `PLAN.md` antes de medir, validada
con el MCP real por stdio, `validate_plan kind='lateral'` 17/17
(`mcp_validate.json`); propuesta en `MCP-PROPUESTA.md`. Evidencia:
`experiment.py`, `results.json`, `ckpt.json`, `run.log`. Reloj
931,3 s con Pool(4), dentro del presupuesto declarado (<30 min);
humo de cordura semilla 999 fuera de puerta, sin ajustar parámetros.

## Hipótesis probada

Ayer la elaboración en semilla fue NEGATIVO (−0,42 dolores cobrando
supervivencia) mirando la misma evidencia lado×clase y vetando. Hoy:
(1) información nueva = el orden de la secuencia decisiva, que las
cuentas acumulativas own_side_counts pierden, comprimida en una
posterior de dos códigos latentes actualizada desenlace a desenlace
(contexto más largo que lado×clase); (2) acción nueva = la posterior
escribe/olvida cuentas en vez de vetar: al llegar el código contrario
a >= 0,85 (enfriamiento 20 decisivos), intercambia clase dentro de
cada lado en own_side_counts y parte por la mitad, sin rodeo forzado.

## Base reproducida cifra a cifra

Entrenamiento idéntico: muertes 0,017, comidas 672,03, dolores 35,38,
bytes 3021,4 media / 3024 máx. Pieza apagada reproduce la base 186
cifra a cifra 60/60 en bayas y deriva larga. Candidato máx 3041 B.

## La información nueva SÍ existía (diagnóstico declarado)

Prequential sobre la secuencia decisiva de la base en deriva larga
heredero (4.689 desenlaces, predecir cada uno solo con el pasado):
log-loss celda acumulativa sin orden **1,5954** y exactitud 48,2 %,
frente a posterior de secuencia **0,5024** y exactitud **82,0 %**.
La secuencia contiene mucha información que la celda acumulativa no
tiene — con el matiz honesto de que parte de la ventaja es olvidar/
régimen (los totales heredados extremos quedan mal tras la deriva y
nunca se corrigen), no solo orden puro.

## Resultados (60 semillas, supervivencia % / comidas / dolores)

| brazo, deriva larga | heredero | fresh | dosis |
|---|---|---|---|
| base 186 | 80,0 / 68,23 / 9,92 | 88,3 / 75,63 / 10,25 | — |
| **candidato escribir** | **81,7 / 62,22 / 15,13** | **81,7 / 70,98 / 11,45** | 1,45 escrituras |
| constante (escribe cada 20) | 80,0 / 61,13 / 16,82 | — | 3,50 |
| revuelto (celda permutada) | 71,7 / 60,35 / 12,78 | — | 1,08 |
| ablación veto (acción de ayer) | 76,7 / 64,48 / 9,50 | — | 16,63 vetos |
| ablación sin orden (totales) | 80,0 / 63,70 / 13,03 | — | 0,83 |

No-regresión: bayas heredero idéntico a la base (100,0 / 119,50 /
0,52, dosis 0) y nivel 5 idéntico (91,08 comidas, dosis 0); deriva
vieja heredero empeora: 88,3 / 74,15 / 8,00 -> 73,3 / 62,93 / 12,18,
dosis 1,32. Bytes 3041 <= 4096. Controles no cruzan la cláusula
cuello (constante y revuelto, dolores muy por encima de base − 1,0).

## Puerta literal: NEGATIVO, y no cerca

Cláusula cuello invertida: dolores suben +5,21 heredero (9,92 ->
15,13, pedía <= 8,92) y +1,20 fresh (10,25 -> 11,45, pedía <= 9,25);
comidas −6,01 y −4,65 (margen −2,0); supervivencia heredero +1,7
puntos pero fresh −6,6. Deriva vieja rompe la no-regresión con
creces. Ni PARCIAL: no baja dolores en ningún brazo. La ablación veto
reproduce ayer cifra a cifra (76,7 / 64,48 / 9,50), lo que confirma
que la envoltura y la posterior son las mismas y lo que cambia es la
acción.

## Dónde se perdió la información

La información existía y la acción la destruyó. Escribir oscila:
40/60 semillas heredero escriben 1 vez, 7 escriben 2 y 11 escriben 3,
y a más escrituras más dolores (1 escritura: 14,03 dolores; 2: 20,00;
3: 18,09). Cada intercambio+mitad deja las cuentas de la base en el
espejo pero erosionadas, mientras el resto de piezas de la base
(bonus, bits escritos, rachas) sigue en el régimen viejo: el
organismo come veneno con cuentas recién reescritas, la posterior lo
lee como otro cambio de régimen y vuelve a escribir. El daño es
temprano: dolores200 heredero 2,37 -> 4,88. La ablación sin orden
escribe menos (0,83) y duele menos (13,03) que el candidato: el orden
hace la posterior más segura y por tanto escribe más, amplificando el
error de la acción. Constante escribiendo a ciegas es lo peor
(16,82): escribir cuentas es una acción cara en sí misma, no un
sustituto gratis del veto. Lección medida: en la semilla, saber el
régimen (82 % prequential) no basta; hace falta una acción que use
ese saber sin destrozar el estado que la base ya elaboró — ni vetar
(cobra supervivencia) ni reescribir (cobra dolores y comidas).

## Límites honestos

Subconjunto de la puerta (bayas, deriva vieja/larga, nivel 5, bytes),
capa fuera del entrenamiento, una sola forma de escritura
(intercambiar clase + mitad, umbral 0,85, enfriamiento 20) sin
ajustar tras ver la puerta. No prueba que toda elaboración con
información nueva falle en la semilla; prueba que esta información,
con esta acción, pierde. El diagnóstico prequential mezcla orden y
olvido/régimen, declarado arriba.

## Siguiente pieza propuesta (sin encolar, la cadena elige)

No llevar la escritura a la cadena. Si la posterior de secuencia ha
de pagar, que su acción sea graduada y reversible sobre la decisión,
no sobre las cuentas: p. ej. rebajar el bonus de la base en proporción
a la duda del régimen (sin rodeo forzado ni reescritura), o usarla
solo para olvidar (partir cuentas) sin intercambiar, cada una con la
misma puerta cuello y el diagnóstico prequential como control de que
la información sigue ahí. Nada encolado.

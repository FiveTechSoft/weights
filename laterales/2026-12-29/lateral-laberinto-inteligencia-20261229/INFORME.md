# Laberinto inteligencia (2026-12-29)

Antonio: «laberintos». **POSITIVO 5/5 tras retorno y
corrección, todo con MCP** (`validate_plan` 17/17 en
PLAN.md y 17/17 en PLAN-CORRECCION.md, antes de medir;
ronda 187 intacta, nada encolado, sin push).

## Fácil

Un laberinto perfecto es un árbol: toca todas las celdas
sin ciclos, así que entre dos celdas hay exactamente un
camino. Esa organización deduce: la receta de la semilla
(8 bytes) regenera el laberinto y acierta el **100%** de
las distancias de camino selladas, pares nunca
preguntados. El aprendiz, que solo ha palpado el 85% de
los muros y vivido 200 distancias, reconstruye el
laberinto casi exacto y acierta **99,73%** sellado con un
mapa destilado de 26 bytes. Los mismos bytes revueltos:
0%. La tabla que memoriza 200 caminos vividos en 600
bytes: 5,3% ante lo nuevo.

## Principal PARCIAL honesto y corrección

Principal (results.json): receta 100%, aprendiz 56,6%
frente a puerta ≥90%, revuelto 0%, constante/tabla 5,3%.
Causa medida: de 27 adyacencias no vividas, la
restricción de árbol deduce 10,5 sin verlas (ciclo →
muro forzado, puente → pasillo forzado); quedan ~16,5
libres y cada una mueve muchas distancias exactas, así
que completar muestreando a ciegas acierta poco. Además
el aprendiz desperdiciaba las 200 distancias vividas.

Corrección de una cosa, puerta nueva declarada antes
(PLAN-CORRECCION.md), misma vida y mismos 26 bytes: usar
las distancias vividas como restricción y buscar exacto
sobre lo libre. De media 2.072 árboles candidatos
probados, sobrevive **1,3** compatible con todo lo
vivido —en 9 de 10 semillas, uno solo: el laberinto
verdadero queda identificado sin haberlo visto entero—.
Aprendiz corregido: **99,73%** sellado (97,33% la semilla
con 4 supervivientes, 100% las demás).

## Cifras (medias 10 semillas, 300 pares sellados/semilla)

| Brazo | Bytes que viajan | Sellado % | I |
|---|---:|---:|---:|
| Receta semilla | 8 | 100,0 | 12.500 |
| Aprendiz corregido | 26 | 99,73 | 3.835,9 |
| Aprendiz principal | 26 | 56,6 | 2.176,9 |
| Revuelto mismos bytes | 26 | 0,0 | — |
| Constante | — | 5,3 | — |
| Tabla memoriza | 600 | 5,3 | — |

Alcance: 4.950 pares con camino deducible; 618,8
combinaciones/byte la receta, 190,4 el aprendiz. Vida:
153 de 180 adyacencias palpadas y 200 distancias
vividas por semilla.

## Límite honesto

Laberinto perfecto 10×10 y familia de árbol dada: la
restricción que deduce es la forma declarada, los valores
se descubren viviendo. Vida abundante (85% de muros).
No es orientarse en un laberinto real desconocido ni
laberintos con ciclos o trampas, donde la restricción ya
no fuerza. Siguiente pieza sin encolar: vida escasa
(50% de muros) y laberintos con ciclos, para ver dónde
rompe.

Ficheros: PLAN.md, PLAN-CORRECCION.md, experiment.py,
correccion.py, mcp_validate.py/.json,
mcp_validate_correccion.py/.json, results.json,
results-correccion.json.

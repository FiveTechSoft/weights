# Informe: comprimir coste por palabra (2026-12-30)

**POSITIVO tras retorno y corrección, todo con MCP**
(`validate_plan` 17/17 antes de medir en PLAN.md y en
PLAN-CORRECCION.md, más `server_info` y `round_status`;
ronda 187 intacta, nada encolado, sin push).

Fácil: antes cada palabra viajaba con su código entero,
16 bytes. Ahora las palabras comparten un libro pequeño
de piezas prototipo: el código de 16 dimensiones se parte
en 4 trozos, cada trozo se sustituye por el número de su
pieza más parecida en el libro, y la palabra viaja como
4 números de 4 bits: 2 bytes. El libro compartido viaja
una sola vez, a 4 bits por coordenada: 128 bytes.
Mismas 945 frases reales, mismas preguntas selladas que
la pieza anterior (palabra enmascarada entre 8, azar
12,5%, 200 por semilla, 10 semillas).

| Brazo | B/palabra ef. | Bytes | Sellado % | Revuelto % | I |
|---|---:|---:|---:|---:|---:|
| base16 (antes) | 16,12 | 2120 | 45,8 | 13,9 | 15,0 |
| dim16_int4 | 8,12 | 1068 | 44,8 | 13,35 | 29,4 |
| dim8_int8 | 8,12 | 1068 | 40,75 | 12,95 | 26,0 |
| pq4x16 libro int8 | 4,07 | 535 | 42,05 | 14,95 | 50,7 |
| dim8_int4 | 4,12 | 542 | 40,7 | 13,15 | 50,8 |
| dim4_int8 | 4,12 | 542 | 33,6 | 12,7 | 38,6 |
| signo32 | 4,12 | 542 | 34,25 | 16,0 | 33,7 |
| pq2x16 libro int8 | 3,07 | 404 | 39,15 | 14,65 | 60,7 |
| **pq4x16 libro int4** | **3,10** | **407** | **41,85** | **13,55** | **69,5** |
| pq2x16 libro int4 | 2,10 | 276 | 38,5 | 14,45 | 87,3 |

El candidato de la corrección pierde solo 3,95 puntos
de sellado frente a base16 (45,8 → 41,85) viajando con
5,2 veces menos bytes (2120 → 407): I sube de 15,0 a
69,5, 4,6 veces. Controles: frecuencia 12,85%,
constante 11,25%, revuelto mismos bytes 13,55%.
Determinismo repetido idéntico.

Principal NEGATIVO honesto: la regla de elección
declarada (mayor I entre brazos <= 4,5 B/palabra) eligió
pq2x16, I = 60,7 pero sellado 39,15% < 40%. Y los brazos
que mantenían el sellado no cruzaban I >= 60 porque el
libro int8 de 256 B pesaba casi tanto como los índices
de todo el vocabulario. Retorno y corrección, una cosa:
el libro viaja a 4 bits (128 B) y el candidato queda
fijado antes de medir. Misma puerta, cruzada 4/4:
sellado 41,85 >= 40, coste 3,10 <= 4,5 B/palabra,
controles <= 22, I = 69,5 >= 60, rechazo 100%.

La frontera se ve en pq2x16 libro int4: I = 87,3, el
mayor, pero sellado 38,5% no cruza la cláusula de
sellado. Comprimir más sigue subiendo I y bajando el
sellado; la puerta manda sobre I, no al revés. Y
dim16_int4 guarda casi todo el sellado (44,8%) a mitad
de bytes: si el sellado importa más que I, ese es el
punto dulce intermedio.

Límite honesto: vocabulario pequeño (131,5 palabras);
el libro compartido se amortiza mejor con vocabulario
grande —el coste efectivo tendería a 2 B/palabra— pero
eso no está medido aquí. Corpus real pero técnico y
pequeño; forma de compresión dada, valores descubiertos
viviendo frases reales; adivinar palabra enmascarada
entre 8 no es hablar español abierto; palabra nueva sin
vida no tiene código y se rechaza. Lo que demuestra: el
código atado desde frases reales se comprime a una
quinta parte de bytes perdiendo unos 4 puntos de
sellado, compartiendo piezas entre palabras en vez de
guardar cada palabra entera.

Propuesta MCP en MCP-PROPUESTA.md. Sin commit ni push;
nada encolado; la cadena elige.

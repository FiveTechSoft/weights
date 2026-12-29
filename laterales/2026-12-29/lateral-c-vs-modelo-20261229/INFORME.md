# C vs nuestro modelo, escala comun (2026-12-29)

Antonio: «Compara la inteligencia del lenguaje c con nuestro
modelo», «Comparalos en una escala comun». Todo con MCP:
validate_plan 17/17 en PLAN.md y 17/17 en PLAN-CORRECCION.md
antes de medir. Ronda 187 intacta, nada encolado, sin push.

Escala comun, la de hoy: **I = (sellado% - revuelto%) / bytes
que viajan x 1000** y alcance = combinaciones deducibles/byte.
Brazo C nuevo: subconjunto declarado (int/double/char,
+ - * / %, comparaciones, asignacion, return, if, for),
600 programas de juicio y 300 de prediccion sellados, verdad
por gcc real (-std=c11 -Werror, compilar y ejecutar).
Nuestro modelo: geometria compleja de hoy recuentada desde
su results.json (139 nodos, POSITIVO 5/5).

## Tabla, receta contra receta

|  | C-mini | Nuestro modelo |
|---|---:|---:|
| Bytes receta | 32 | 16 |
| Sellado | 99.67% (juicio 100, prediccion 99.33) | 100% |
| Revuelto mismos bytes | 27.58% | 45.77% |
| **I** | **2252.8** | **3389.4** |
| Alcance familia | 600475 programas | 16926 frases |
| Combinaciones/byte | 18764.8 | 1057.9 |

Lectura facil: en inteligencia concentrada (I) ganamos
nosotros, 1.5 veces, porque nuestra receta es la mitad de
bytes y deduce todo su mundo. En alcance por byte gana C,
17.7 veces, porque su familia de programas es mucho mayor:
cada relacion de C se combina con muchas mas. Y eso es solo
el subconjunto: el alcance de C completo no esta acotado,
deduce programas reales; nuestro mundo son 139 nodos.

Controles C: tabla memorizada 0.0% sellado (4800 bytes),
constante 25.17%. La prediccion C no llega a 100 (99.33):
2 de 300 desbordan el int al multiplicar en bucle y gcc y
el interprete de la receta difieren en el desbordamiento,
comportamiento no definido en C real.

## Contabilidad de sistema completo (secundaria)

Si se cuenta el sistema entero que viaja, la foto cambia:
gcc instalado ocupa 63911875 bytes, I de sistema 0.001128;
nuestro aprendiz ocupa 1166 bytes con I=46.4 ya medido hoy.
C paga su alcance real con un compilador enorme; nosotros
pagamos poco porque nuestro mundo es miniatura.

## Veredicto y limites

**Principal PARCIAL honesto** (1 solape vivido/sellado en la
tabla), **correccion POSITIVO 5/5** cambiando una cosa:
vividos disjuntos por construccion, misma puerta.

Limites honestos: mundos distintos y alcances no homogeneos
(programas de un lenguaje real contra frases geometricas);
la receta C-mini y su codificacion de 32 bytes se dan
declaradas, como nuestra receta de 16: otra codificacion
cambia I, la escala compara bajo la misma contabilidad
declarada, no es una constante de la naturaleza. La forma
se da en ambos; ninguno descubre su gramatica aqui.

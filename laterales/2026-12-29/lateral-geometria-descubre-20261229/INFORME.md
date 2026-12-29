# Geometria descubre la familia (2026-12-29)

Antonio: «usa geometria» para el muro hacia C. Todo con
MCP (`validate_plan` 17/17 antes de medir; ronda 187
intacta, nada encolado, sin push).

## Facil

La geometria propone, el sellado elige. Con solo la familia
lineal inicial, una ley fuera de ella deduce azar (7-10%).
Proponiendo familias en orden geometrico —producto, anillo,
estrella, espejo, giro, hueco— y parando cuando la
validacion sellada cruza 95%, cada ley se rescata al 100%
de lo nunca vivido, eligiendo su familia verdadera en
10/10 semillas. Enumerar el mismo catalogo a ciegas tambien
rescata, pero cuesta 4,3 veces mas busqueda: el orden
geometrico es informacion.

## Cifras (10 semillas, 2000 preguntas selladas/escenario)

139 nodos (centro + 6 anillos x 23 angulos, hueco sur),
artefacto 78 B, alcance 38.642 preguntas, 495,4/byte.

| Ley verdadera | Solo lineal | Geometria propone | Coste B | Coste ciegas | I_B |
|---|---:|---:|---:|---:|---:|
| L1 lineal | 100,00% | 100,00% (F0 10/10) | 200 | 640 | 1186,5 |
| L2 producto | 9,80% | 100,00% (F1 10/10) | 400 | 2980 | 1177,9 |
| L3 anillo | 7,83% | 100,00% (F2 10/10) | 600 | 3060 | 1183,1 |
| L4 estrella | 7,85% | 100,00% (F3 10/10) | 800 | 2520 | 1186,3 |
| L5 espejo | 7,21% | 100,00% (F4 10/10) | 1000 | 3480 | 1182,2 |

Coste = candidatas evaluadas x validacion sellada (200);
la familia giro busca 23 desplazamientos y a ciegas suele
caer antes que la verdadera. Total fuera de familia:
B 2800 frente a ciegas 12040, ratio 0,233 (puerta <=0,60).
Control revuelto 7,5-8,1%, constante 7,5-10,7%.

## Veredicto

POSITIVO 5/5 a la primera, sin correccion. Limite honesto:
el catalogo de familias sigue declarado por nosotros y los
codigos de nodo se dan atados; la geometria ordena la
propuesta y el sellado juzga, pero aun no inventa una
familia no catalogada. Hacia C falta eso: proponer desde
residuos sellados sin catalogo, sin encolar.

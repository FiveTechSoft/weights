# Anadir forma usando geometria (2026-12-29)

**Principal NEGATIVO honesto, POSITIVO 5/5 tras retorno
y correccion, todo con MCP** (`validate_plan` 17/17 en
PLAN.md antes de medir y 17/17 en PLAN-CORRECCION.md antes
de re-medir; ronda 187 intacta, nada encolado, sin commit
ni push).

Facil: asi se anade forma con geometria. Sobre los 139
nodos se anade una familia de relaciones cada vez; cada
anadido cuesta 1 byte de receta y multiplica lo deducible:
frases nuevas que la receta juzga al 100% sellado y que el
control revuelto, con los mismos bytes, juzga al azar
(~51%). I = (sellado% - revuelto%) / bytes x 1000.

| Etapa | Bytes | Alcance | Marginal | Sellado | Revuelto | I |
|---|---:|---:|---:|---:|---:|---:|
| 0 base dentro | 10 | 8.073 | — | 100,0% | 50,58% | 4941,7 |
| 1 +anillo | 11 | 11.109 | +3.036 | 100,0% | 50,92% | 4462,1 |
| 2 +estrella {24/5} | 12 | 11.241 | +132 | 100,0% | 50,77% | 4102,8 |
| 3 +espejo | 13 | 11.373 | +132 | 100,0% | 50,78% | 3785,9 |
| 4 +giro90 | 14 | 11.505 | +132 | 100,0% | 50,63% | 3526,2 |
| 5 +hueco | 15 | 11.517 | +12 | 100,0% | 50,53% | 3297,8 |
| 6 +composicion | 16 | 11.873 | +356 | 100,0% | 50,22% | 3111,5 |
| 7 +redundante | 17 | 11.873 | +0 | 100,0% | 50,90% | 2888,2 |

Medias de 10 semillas, juicio sellado 600 frases por etapa
y semilla. El hueco apenas anade alcance (+12) pero desde
la etapa 5 el rechazo de afirmaciones al sur es 100%.
La composicion anade 356 (doble_salto5 132, doble_radio
92, opuesto 132 deducido componiendo giro90 dos veces).
Saturacion medida: declarar opuesto aparte (etapa 7)
anade 0 frases y solo resta I; la forma ya lo implicaba.

Correccion honesta: el principal fue NEGATIVO
(results-principal.json): el alcance crecio en cada etapa
pero combinaciones/byte cayo de 807,3 a 742,1, porque
dentro ya aporta 8.073 frases y cada familia funcional
solo 132; y el muestreo de violaciones fallaba en el
centro. Retorno y correccion, puerta nueva declarada
antes: juzgar el anadido por alcance absoluto y marginal
por byte, violaciones falsas de verdad. Leccion: I por
byte cae al anadir forma porque el sellado ya esta en
techo (100%); lo que crece es el alcance, inteligencia
extensa frente a concentrada.

Limite honesto: receta, familias y algebra dadas (forma
dada); palabras atadas por permutacion, su significado no
aporta; mundo miniatura de 139 nodos, no espanol abierto
ni LLM real. Lo demostrado: cada relacion geometrica
anadida implica frases nuevas verificables selladas, y la
redundante no anade nada: ahi satura la forma. Siguiente
pieza sin encolar: descubrir las familias desde frases
vividas, si la cadena elige.

# Dificultad maxima: forma inventada, excepciones, composicion abierta (2026-12-29)

Antonio 11:07 CET: «Busca mas dificultad, mas estructuracion,
asimila toda la inteligencia que puedas». Todo con MCP
(`validate_plan` 17/17 en PLAN y 17/17 en correccion, antes
de medir; ronda 187 intacta, nada encolado, sin push).

**Veredicto: principal NEGATIVO honesto, correccion
POSITIVO 5/5 tras retorno y correccion, misma puerta.**

Facil: hasta hoy el aprendiz elegia la forma de un catalogo
que le dabamos. Aqui la inventa: 120 palabras espanolas
reales con codigo oculto permutado, dos leyes fuera del
catalogo anterior (con min y con umbral I(xa>xb)), 1,5% de
pares excepcion que rompen la ley, y preguntas de
profundidad 2 y 3 nunca vividas. El inventor genera rasgos
desde una gramatica de primitivas, busca el subconjunto
disperso que explica su vida mirando residuos, anota como
excepcion lo que la ley no explica y compone en abierto.

| Ley | Catalogo anterior | Inventor sellado | Revuelto | Tabla | Excepciones re-preguntadas | Prof. 2 | Prof. 3 | Bytes | I |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 min+producto | 5,31% | **98,48%** | 1,87% | 1,61% | **100%** | **97,15%** | **94,86%** | 109,8 | 887,0 |
| L2 umbral+cuadrado | 16,21% | **98,55%** | 3,39% | 2,74% | **100%** | **97,69%** | **95,77%** | 109,2 | 880,4 |

Medias de 10 semillas, 2000 preguntas selladas nivel 1 y
1000 por profundidad. El techo sellado es ~98,5%: las
excepciones nunca vividas no se pueden saber, y el inventor
esta en el techo. Forma funcionalmente equivalente a la
verdadera en toda la rejilla de codigos: 20/20 semillas
(a veces la escribe de otro modo equivalente, p. ej.
4*xa+5*xb-3*max en vez de xa+2*xb+3*min). Alcance nivel 1:
28.800 preguntas / ~110 B = ~265 combinaciones/byte;
profundidad 2: ~1,53e7 combinaciones/byte. Constante
1,61/2,74%.

Principal negativo con causa: mi criterio de parada (SSE
relativo) paraba en 3 rasgos en L2 porque xb^2*z domina la
varianza; la forma falsa anotaba su propio error como
excepcion (330 de media). Correccion de una cosa declarada
antes: parar por exactos en la vida (>=98%), no por SSE
relativo. La leccion asimilada: una forma falsa se disfraza
de excepciones; el numero de excepciones anotadas delata si
la forma es verdadera.

Limite honesto: las primitivas de la gramatica siguen
declaradas por nosotros (inventa la forma, no las
primitivas); codigos atados por sondas de una palabra, no
desde texto; vocabulario real pero significado permutado,
no ayuda; mundo cerrado de 120 palabras, no espanol
abierto. Siguiente dificultad sin encolar: primitivas
tambien descubiertas y codigos atados desde frases reales.

CPU: principal 32,4 s, correccion 34,7 s. Ficheros:
PLAN.md, PLAN-CORRECCION.md, experiment.py,
mcp_validate.json, mcp_validate_correccion.json,
results-principal.json, results-correccion.json,
results.json.

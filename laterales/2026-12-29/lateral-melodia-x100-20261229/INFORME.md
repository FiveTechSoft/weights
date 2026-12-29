# Melodia clasica x100 alcance deducible (2026-12-29)

**Principal NEGATIVO honesto, POSITIVO 6/6 tras retorno y
correccion, todo con MCP** (`validate_plan` 17/17 en PLAN.md
y 17/17 en PLAN-CORRECCION.md, antes de medir; ronda 187
intacta, nada encolado, sin push).

Facil: 100 veces mas inteligente en porcentaje no existe,
porque el techo es deducir el 100% de lo sellado y la melodia
anterior ya estaba ahi (I=1250). Lo que si crece 100 veces es
el alcance: cuantas frases distintas deduce la receta sin
haberlas oido, por byte que viaja. Antes: 40 combinaciones
en 60 bytes, 0,667 combinaciones/byte. Ahora: relaciones
independientes que se multiplican (2 motivos x 6
transformaciones clasicas x parametro 9 x rotacion ritmica 8
x registro 3 x 4 cadencias), enumeradas exactas: **9408
frases distintas deducibles en una receta de 54 bytes,
174,2 combinaciones/byte, 261 veces el alcance anterior**
(235 veces en combinaciones totales).

Pieza: 32 frases de 2 compases por formula de programa,
64 compases 4/4 a 120 bpm, 128 segundos, 384 notas de
melodia y 512 de bajo alberti, 100% en escala, cierre
perfecto en casa. Sellado: 400 frases nunca en la pieza,
4800 notas: receta **100%**, mismos bytes revueltos 22,19%,
constante 5,69%, tabla memorizada de 768 bytes 6,81%.
I=1440,9, solo 1,15 veces el anterior: el techo de ley manda
en porcentaje, el alcance manda en combinaciones.

Principal negativo registrado (`results-principal.json`):
motivos de grados concentrados, control revuelto 31,02%
sobre el umbral 30%. Correccion de una cosa, puerta
declarada antes y validada por MCP: motivos de intervalos
amplios, grados 0..7 repartidos; misma gramatica y bytes.

MIDI entregado:
`~/workspace/your_files/melodia-clasica-x100-20261229.mid`
(8168 bytes, cabecera MThd, 3 pistas: meta, melodia, bajo).
Copia en scratch `melodia-x100.mid`. Reproducible:
`python3 experiment.py` regenera MIDI y `results.json`.

Limite honesto: gramatica clasica dada, no descubierta; el
100% mide la receta, no un aprendiz; el alcance cuenta
frases deducibles de la gramatica, no todas igualmente
bellas; gusto no medido. Friccion MCP: el servidor exige el
venv del workspace, anotada en `mcp_validate.py`. Siguiente
sin encolar: descubrir los motivos desde ejemplos sellados.

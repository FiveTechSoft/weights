# PLAN-CORRECCION — Extraer Qwen, retorno y corrección (2026-12-29)

Lateral fuera de la cadena, ronda 187 intacta, sin commit ni push,
nada encolado, no se toca la cadena. Puerta declarada aquí ANTES de
medir la corrección y validada con el MCP real
(`validate_plan kind='lateral'` por stdio, `model_summary` ya
ejercitado en el plan principal). Veredicto honesto, la puerta no se
mueve tras medir.

## Principal NEGATIVO y causa

Principal (`results.json`): sellado 66,7% (32/48), constante 12,5%,
pesos aleatorios 12,5%, artefacto 1632 B, pieza apagada exacta, pero
revuelto 35,4% > 25%: cláusula 2 rota, NEGATIVO literal.
Causa medida: el control barajaba vectores entre relaciones, pero los
candidatos sellados son del tipo B de su relación y los vectores
morfológicos (plural/pasado/comparativo) apuntan parecido; un vector
equivocado aún aterriza en la zona B y la identidad de A hace el
resto. Ese control filtra el tipo de respuesta: no es un revuelto de
los mismos bytes, es otra relación válida a medias.

## Corrección: una sola cosa

Mismo artefacto, misma extracción, mismos pares, misma dim 8, mismos
bytes. Solo cambia el control revuelto: permutar la asignación
palabra→código entre las 198 palabras con semilla declarada 0 (mismos
bytes viajeros, estructura destruida), vectores de relación intactos.
El revuelto entre relaciones del principal se sigue reportando como
secundario con su cifra, sin gobernar. Medida en retenido, fuera de
distribución (OOD): las mismas 48 preguntas selladas. Métrica
secundaria con umbral declarado: brecha sellado − revuelto ≥ 25
puntos. Controles: constante, pesos aleatorios y pieza apagada como
en el principal; checkpoint `results-correccion.json`.

## Puerta literal de la corrección (antes de medir)

POSITIVO si todo, mismos umbrales del principal:
1. Sellado ≥ 50%.
2. Revuelto (códigos permutados) ≤ 25% y constante ≤ 25%.
3. Real − pesos aleatorios ≥ 30 puntos.
4. Bytes ≤ 4096.
5. Pieza apagada reproduce cifra a cifra.

PARCIAL si controles limpios (2,5) y sellado entre 35% y 50%.
NEGATIVO en cualquier otro caso. Presupuesto de bytes y riesgos como
en el plan principal; parada declarada igual: si algo no carga se
declara el incidente. Nada encolado; siguiente pieza solo propuesta.

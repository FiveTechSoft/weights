# ¿Un LLM con La lápida templaria descifrada? — NEGATIVO (2026-12-28)

Lateral fuera de cadena, ronda 187 intacta, nada encolado, sin commit/push.
Puerta en PLAN.md, validada con el MCP (`validate_plan` lateral ok tras
añadir sus cláusulas; `round_status` 187 consistente). Texto protegido:
extracción solo en memoria//tmp, nada volcado al repo.

## Datos
PDF escaneado (Canon, 2014) con OCR incrustado decente: 179 págs,
55.705 tokens entrenamiento / 13.956 retenido (cada 5ª página),
vocabulario 2.430, OOV retenido 21,1%, 98% tokens con vocal.
Ruido en pies de foto; cifras de orden de magnitud.

## Resultados (bpb retenido, menor mejor)
| vía | bpb | top-1 | bytes que viajan |
|---|---|---|---|
| constante (unigrama) | 1,341 | — | 18.727 |
| (a) tabla bigrama | **1,059** | 25,4% | 121.922 |
| (b) forma grafo sefirot calibrada | 1,295 | 5,6% | 43.071 |
| forma sin grafo | 1,295 | 5,5% | 43.071 |
| forma grafo barajado | 1,294 | 5,5% | 43.071 |
| forma vectores barajados (sin calibrar) | 1,674 | 3,3% | 43.071 |
| tabla entrenamiento barajado | 1,425 | 18,7% | — |
| referencia bytes orden 3 | 2,373 | — | 120.910 |

Forma = vectores SVD-PMI sin backprop dim 10 (sefirot), 10 cúmulos
suavizados sobre los 22 senderos, copia en contexto; tau/mezcla
calibrados en validación interna, retenido intacto.

## Veredicto según puerta: NEGATIVO
La forma mejora al constante solo 0,046 bpb (puerta: ≥0,5) y pierde
contra la tabla (1,295 vs 1,059), aunque viaja en menos de la mitad
de bytes. El grafo de senderos no aporta nada medible: barajado rinde
igual. La geometría del libro, usada como arquitectura, no paga con
55 mil tokens: la similitud temática no predice la siguiente palabra;
la tabla memoriza la fraseología y gana en retenido del mismo libro.

## Qué significa
Sí se puede construir un artefacto que predice texto del libro —eso ya
es un nano-modelo—, pero no un LLM de verdad desde este libro solo:
poco texto, 21% de palabras nunca vistas y ninguna ley componible
extraída. Como semilla de forma es inspiración; como dataset, no basta.
Candidato sin encolar: usar la estructura solo si una ley del dominio
la hace componer (como en alias/escalera), no como grafo decorativo.
Mejora MCP propuesta: validate_plan podría aceptar «bytes que viajan»
como cláusula de bytes sin exigir la frase «presupuesto de bytes».

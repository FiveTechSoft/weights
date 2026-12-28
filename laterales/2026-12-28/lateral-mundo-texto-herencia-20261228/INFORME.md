# Mundo texto: herencia con deriva de vocabulario (2026-12-28)

Antonio ordenó push y continúa; siguiente generalización propuesta
tras tres puertas + vectores con offset + deriva de ley. Lateral
fuera de la cadena, ronda 187 intacta, nada encolado, sin commit
ni push. Puerta declarada antes en `PLAN.md`, validada con el MCP
real por stdio `validate_plan kind='lateral'` 17/17 antes de
medir cada intento (`mcp_validate.json`), más `server_info` y
`round_status` de solo lectura. Texto propio del proyecto
(WSP-LANG.md, 38.493 palabras), sin texto protegido ajeno.

## Veredicto en una frase

**NEGATIVO en los dos intentos, sin maquillar.** Re-etiquetar el
vocabulario derivado por contextos ancla recupera algo más de la
mitad de lo que la deriva quita (candidato 1,414 frente a ciego
1,459 y oráculo 1,374 bpb), pero no cruza la puerta declarada
(≥0,10 sobre el ciego) y re-elaborar el artefacto desde la sonda
escasa del heredero gana de largo (1,255): en texto cronológico,
la sonda reciente vale más que la herencia congelada.

Símil: heredar el diccionario y re-etiquetar los frascos nuevos
ayuda, pero el heredero vive en una casa que ya cambió de temas;
con su propia sonda reciente se hace un diccionario mejor que el
heredado re-etiquetado.

## Qué se midió

Cortes cronológicos: padre 60% (23.095 palabras), sonda del
heredero 10% (3.850), validación 10% (3.849, solo rollback),
retenido 20% (7.699) nunca usado para construir ni emparejar.
Vocabulario 384 palabras + UNK. Artefacto padre sin backprop:
vectores SVD-PPMI dim 8 factores separados int8, copia top-256
contextos de dos palabras, símbolos K=24, unigrama; mezcla
elegida en validación interna del padre (vec 0,2 / copia 0,3 /
símbolos 0,5 / unigrama 0,0, escala 2). Bytes que viajan 9.306
+ lista de vocabulario 2.499 aparte; mapa local 192 B no viaja.
Deriva: 96 palabras frecuentes (rangos 15..180, 5 semillas)
sustituidas por superficies nuevas en sonda, validación y
retenido. Candidato: firma de vecinos ancla en la sonda frente a
firma del padre, Hungarian uno a uno, dos rondas de refinamiento
con vecinos traducidos, artefacto congelado, rollback si no
mejora al ciego en validación (no se disparó en ninguna semilla).
bpb de palabras, no comparable con el artefacto de bytes 4,1275.

## Intento 1: defecto de medida declarado

Fundir las palabras derivadas en UNK abarataba al ciego:
candidato=ciego 0,726 tras rollback en 5/5, oráculo 0,923 peor
que el ciego, imposible como recuperación. Predecir la clase
fundida cuesta menos bits que la palabra concreta. NEGATIVO con
medida inválida; se declaró la corrección en `PLAN.md` antes del
intento 2, misma puerta sin aflojar: OOV verdadero excluido de
la puntuación y P(UNK)/96 para la superficie nueva concreta en
ciego y constante. Evidencia: `experiment-intento1.py`,
`results-intento1.json`.

## Intento 2: cifras (medias 5 semillas, bpb retenido)

| brazo | bpb |
|---|---|
| todo (re-elaborar desde sonda) | **1,255** |
| oráculo (mapa verdadero) | 1,374 |
| **candidato re-etiquetado** | **1,414** |
| ciego (nueva = UNK) | 1,459 |
| constante/unigrama | 1,499 |
| barajado | 1,520 |
| sin_vectores / sin_copia / sin_simbolos | 1,429 / 1,462 / 1,454 |

Emparejamiento exacto 24,6% (inicial ancla 22,3%; el
refinamiento iterativo suma poco). Rechazo fuera de mundo 5/5,
dentro del mundo no rechaza. Determinismo semilla 0 exacto.
CPU ~3 s.

## Puerta cláusula a cláusula

1. Candidato ≤ ciego−0,10, barajado−0,10 y todo−0,03: **no**
   (−0,045, −0,106 y +0,159 respectivamente).
2. Candidato ≤ oráculo+0,20: sí (+0,040; recupera ~53% de la
   brecha ciego→oráculo de 0,085).
3. Bytes ≤10.240 y cada ablación paga ≥0,005: sí (9.306;
   +0,015/+0,048/+0,041).
4. Rechazo 100% y constante ≥ candidato+0,10: **no** (rechazo
   sí; constante solo +0,086).
Ni siquiera PARCIAL: exigía ≤ ciego−0,05 y quedó en −0,045.

## Lectura y límites honestos

El mecanismo de re-etiquetado funciona a medias con firma
escasa: 24,6% de correspondencias exactas bastan para recuperar
la mitad de la brecha, y el mapa barajado duele (1,520), luego
la firma no es decorativa. Lo que mata la puerta es doble: la
firma con 3.850 palabras de sonda es pobre para 96 palabras, y
el padre cronológico está rancio frente a la sonda reciente —
`todo` ni siquiera necesita heredar—. En los mundos con ley la
herencia ganaba porque la ley no envejecía; en texto real el
mundo deriva también de tema, no solo de vocabulario. Límites:
deriva detectable como superficie nueva, palabras derivadas
frecuentes por diseño, artefacto de palabras, un solo texto
propio, sonda 10% no es vida mínima demostrada.

Siguiente pieza sin encolar, según dónde rompió: firma de
segundo orden o con más vida de sonda para subir el
emparejamiento exacto; herencia refrescada (re-elaborar solo el
peldaño rancio, como en deriva de ley) frente a re-elaborar
todo; o deriva encubierta de nombres existentes. Nada encolado;
la cadena elige.

Evidencia: `PLAN.md`, `experiment.py`/`experiment-intento1.py`,
`experiment2.py`, `results.json`, `results-intento1.json`,
`mcp_validate.py`, `mcp_validate.json` en este scratch.

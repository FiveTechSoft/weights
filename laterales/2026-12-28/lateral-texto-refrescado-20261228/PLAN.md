# Lateral texto refrescado: herencia re-elaborando solo el peldaño rancio (2026-12-28)

Antonio ordenó push y continúa el 2026-12-28; siguiente pieza
propuesta tras mundo texto NEGATIVO (candidato re-etiquetado
1,414, ciego 1,459, oráculo 1,374, todo re-elaborado desde la
sonda 1,255 bpb): herencia refrescada, re-elaborar solo el
peldaño rancio en texto cronológico, con firma de segundo orden
y más vida de sonda. Fuera de la cadena, sin_tocar_cadena,
ronda 187 intacta, sin_push, sin commit ni push, nada_encolado,
repo weights intacto, sin tocar roadmap, MCP del repo,
tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con validate_plan
kind='lateral' antes de medir, más server_info y round_status de
solo lectura; fricción que el uso revele se anota en INFORME.md
sin modificar el repo. Checkpoint: results.json. Presupuesto CPU
segundos: 5 semillas de deriva, una corrida y repetición de
determinismo de la semilla 0.

## Mundo y protocolo declarados

Texto propio del proyecto, licencia declarada: WSP-LANG.md del
repo FiveTechSoft/weights, texto propio sin texto protegido
ajeno, tokenizado en palabras minúsculas [a-záéíóúñü]+. Cortes
cronológicos sin barajar, con más vida de sonda que el lateral
anterior: padre primer 60%; sonda del heredero siguiente 15%;
validación del heredero siguiente 5% (detección de peldaño
rancio, selección de mezcla y rollback, nunca construir
componentes); retenido_ood último 20%, nunca usado para
construir, emparejar, detectar ni ajustar. Validación interna
del padre: último 10% de su 60%, solo mezcla y escala del padre.
Vocabulario 384 palabras más frecuentes del padre + UNK.
Métrica primaria bpb retenido como en el lateral anterior
(bits por token / bytes medios del token), OOV verdadero
excluido de numerador y denominador, y al ciego y la constante
P(UNK)/96 para la superficie nueva concreta. Deriva idéntica:
96 palabras rangos 15..180 por semilla 0..4 sustituidas por
superficies nuevas en sonda, validación y retenido; el heredero
sabe qué superficies son nuevas y qué palabras faltan, no la
correspondencia.

## Artefacto y peldaños

Artefacto padre sin backprop idéntico al lateral anterior, con
cuatro peldaños: vectores SVD-PPMI dim 8 int8, copia top-256
contextos de dos palabras, símbolos K=24 (asignación k-means,
transición y emisión), unigrama; mezcla simplex del padre.
Bytes que viajan por componente como antes, vocabulario aparte,
mapa local 192 B que no viaja: presupuesto de bytes igual en
todos los brazos.

## Candidato declarado: firma segundo orden + refrescar solo lo rancio

1. Re-etiquetado con firma de segundo orden: similitud entre
   superficie nueva (sonda) y palabra desaparecida (padre) =
   0,5 coseno de identidad de vecinos ancla previa/siguiente +
   0,25 coseno de distribución de símbolos de los vecinos +
   0,25 coseno de la media de vectores A+B de los vecinos
   previa/siguiente por separado. Asignación Hungarian uno a
   uno y dos rondas de refinamiento con vecinos traducidos por
   el mapa vigente, como antes. Exactitud del emparejamiento
   solo metrica_secundaria de diagnóstico con umbral de
   metrica secundaria declarado (exactitud >= 50% deseable, no
   puerta), nunca para emparejar.
2. Detección del peldaño rancio de abajo arriba en validación
   del heredero: para cada peldaño (vectores, copia, símbolos,
   unigrama) se construye su versión refrescada desde la sonda
   traducida por el mapa (vectores: SVD-PPMI de la sonda;
   copia: top-256 de la sonda; símbolos: transición y emisión
   de la sonda con la asignación del padre congelada; unigrama:
   frecuencias de la sonda) y se compara el bpb de ese
   componente solo en validación, heredado frente a refrescado.
   Peldaño rancio si el refrescado mejora al heredado en
   >= 0,02 bpb en validación: se refresca ese peldaño y solo
   ese; el resto queda congelado del padre. La mezcla, peldaño
   barato, se re-selecciona siempre en validación (simplex paso
   0,1, escala en {0,5; 1; 2}), igual que el brazo todo.
3. Rollback: si el candidato no mejora en validación al brazo
   sin_refresco (re-etiquetado con artefacto y mezcla del padre
   congelados), se revierte a sin_refresco.

Brazos comparadores, misma sonda, validación y retenido:
- sin_refresco: re-etiquetado segundo orden, todo congelado.
- ciego: herencia sin re-etiquetar, superficie nueva = UNK.
- todo: re-elaborar el artefacto entero desde la sonda (mismo
  método, superficies nuevas), mezcla en validación, sin heredar.
- barajado (control_revuelto): mapa permutado al azar (semilla
  70000+semilla) con el mismo procedimiento completo de
  detección y refresco; si refrescar borrara la herencia, el
  barajado igualaría al candidato.
- constante: unigrama del padre, nueva = UNK.
- oráculo (metrica_secundaria, no puerta): mapa verdadero,
  artefacto congelado; techo de la herencia sin refresco.
Ablaciones del candidato: sin_vectores, sin_copia, sin_simbolos
con pesos renormalizados, reportadas como diagnóstico.
Rechazo fuera de mundo: secuencia con token fuera de
vocabulario padre + superficies nuevas se rechaza 5/5, cero
alucinación; secuencia dentro del mundo no se rechaza.

## Puerta (declarada antes, no se mueve; medias 5 semillas)

POSITIVO si todo, umbral_numerico en cada cláusula:
1. Candidato bpb retenido <= todo - 0,03 y <= ciego - 0,10 y
   <= oráculo - 0,03 (herencia refrescada gana a re-elaborar
   todo y a la herencia congelada perfecta).
2. Candidato <= sin_refresco - 0,05 (el refresco paga) y
   <= barajado - 0,03 (el mapa correcto importa más allá del
   refresco: lo congelado no es decorativo).
3. Bytes que viajan <= 10240 sin contar vocabulario aparte, y
   peldaños refrescados media <= 2,5 de 4 (solo lo rancio, no
   re-elaborar todo con otro nombre).
4. Rechazo fuera de mundo 100% y constante >= candidato + 0,10.
PARCIAL si candidato <= todo - 0,01 y <= ciego - 0,05 con
rechazo 100%. NEGATIVO en otro caso. Veredicto honesto
(veredicto); parada declarada (parada): no se ajustan cortes,
vocabulario, dim, K, copia, deriva, semillas, pesos de firma,
umbral de rancio 0,02, mezcla ni umbrales tras ver resultados;
semilla 0 se repite una vez para determinismo. Riesgos: deriva
detectable como superficie nueva, palabras derivadas frecuentes
por diseño, validación 5% usada para detectar, seleccionar
mezcla y rollback (retenido intacto, declarado), un solo texto
propio, artefacto de palabras no de bytes, refrescar copia y
unigrama puede bastar para igualar a todo sin que lo heredado
pague (lo juzga la cláusula 2 contra barajado). Siguiente pieza
sin encolar según dónde rompa: deriva encubierta, o las tres
puertas en la semilla larga si la cadena lo elige.

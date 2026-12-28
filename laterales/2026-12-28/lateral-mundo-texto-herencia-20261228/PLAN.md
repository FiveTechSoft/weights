# Lateral mundo texto: herencia con deriva de vocabulario (2026-12-28)

Antonio ordenó push y continúa el 2026-12-28; siguiente
generalización propuesta: mundo texto con herencia y deriva de
vocabulario juzgado en retenido, tras tres puertas + vectores con
offset + deriva de ley. Fuera de la cadena, sin_tocar_cadena,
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

Texto propio del proyecto, no protegido ajeno: WSP-LANG.md del
repo (288.695 B), tokenizado en palabras minúsculas
[a-záéíóúñü]+. Cortes cronológicos sin barajar: padre entrena
con el primer 60%; sonda escasa del heredero siguiente 10%;
validación del heredero siguiente 10% (solo rollback);
retenido_ood último 20%, nunca usado para construir, emparejar
ni ajustar. Validación interna del padre: último 10% de su 60%,
solo para elegir pesos de mezcla simplex paso 0,1 y escala
vectorial en {0,5; 1; 2}. Vocabulario: 384 palabras más
frecuentes del padre + UNK. Métrica primaria bpb retenido:
bits por token / bytes medios del token (longitud utf8 + 1);
no comparable con el artefacto de bytes 4,1275, declarado.

Deriva de vocabulario en el heredero: 96 palabras del padre,
muestreadas por semilla entre rangos de frecuencia 15..180,
desaparecen y son sustituidas en sonda, validación y retenido
por 96 superficies nuevas que no están en el vocabulario del
padre (sinónimos nuevos; el heredero sabe qué superficies son
nuevas y qué palabras del padre faltan, no la correspondencia).
El resto del vocabulario es ancla intacta. Semillas 0..4.

## Artefacto del padre: vectores + copia + símbolos + unigrama

Sin backprop. Vectores: SVD de PMI palabra previa -> siguiente,
factores separados A=U·raíz(S), B=V·raíz(S), dim 8, cuantizados
int8 con escala por factor y evaluados des cuantizados.
Copia: top-256 contextos exactos de dos palabras previas con su
continuación mayoritaria; si el contexto viaja, 0,85 a esa
continuación + 0,15 unigrama; si no, unigrama. Símbolos: K=24
códigos por k-means determinista sobre A+B, transición
símbolo->símbolo y emisión proporcional al unigrama dentro del
símbolo. Unigrama suavizado. Mezcla simplex elegida en
validación interna del padre. Bytes que viajan contados por
componente int8/ids: vectores 2·385·8 + escalas, copia
256·(2+2+2+1), símbolos 385 + 24·24, unigrama 385, vocabulario
declarado aparte como lista de palabras (bytes reales):
presupuesto de bytes a igual coste en todos los brazos. El mapa
de re-etiquetado del heredero es adaptación local, no viaja
(convención de laterales anteriores), y se reporta aparte.

## Candidato declarado: re-etiquetar por contextos ancla, validar, rollback

Cada superficie nueva se empareja con una palabra desaparecida
del padre por firma distribucional: distribución de vecinos
ancla (previa y siguiente por separado) en la sonda escasa del
heredero frente a la firma de cada palabra desaparecida en el
entrenamiento del padre; similitud coseno y asignación óptima
uno a uno (Hungarian). Artefacto, vectores, copia, símbolos y
mezcla quedan congelados: solo se traduce el texto del heredero
a ids del padre con ese mapa. Rollback: si en validación del
heredero el candidato no mejora en bpb al brazo ciego, se
revierte al ciego. Se registra exactitud del emparejamiento
contra la correspondencia verdadera solo como
metrica_secundaria de diagnóstico con umbral de metrica
secundaria declarado (exactitud >= 50% deseable, no puerta),
nunca para emparejar.

Brazos comparadores, misma sonda y mismo retenido:
- ciego: herencia sin re-etiquetar, superficie nueva = UNK.
- todo: re-elaborar el artefacto entero desde la sonda escasa
  del heredero (mismo método y vocabulario con superficies
  nuevas), sin heredar nada del padre.
- barajado (control_revuelto): mapa superficie->desaparecida
  permutado al azar (semilla 70000+semilla).
- constante: unigrama del padre, nueva = UNK.
- oráculo (metrica_secundaria, no puerta): mapa verdadero;
  techo de recuperación.
Ablaciones del candidato sin_vectores, sin_copia,
sin_simbolos con pesos renormalizados sin re-ajustar.
Rechazo fuera de mundo: secuencia con token fuera de
vocabulario padre + superficies nuevas se rechaza, 5/5, cero
alucinación; secuencia dentro del mundo no se rechaza.

## Puerta (declarada antes, no se mueve; medias 5 semillas)

POSITIVO si todo, umbral_numerico en cada cláusula:
1. Candidato bpb retenido <= ciego - 0,10 y <= barajado - 0,10
   y <= todo - 0,03.
2. Candidato <= oráculo + 0,20 bpb (recupera casi todo lo que
   la deriva quitó, sin conocer la correspondencia).
3. Bytes que viajan <= 10240 sin contar lista de vocabulario
   declarada aparte; ablaciones sin_vectores, sin_copia y
   sin_simbolos cada una >= candidato + 0,005 bpb (cada pieza
   presente paga).
4. Rechazo fuera de mundo 100% y constante >= candidato + 0,10.
PARCIAL si candidato <= ciego - 0,05 y <= barajado - 0,05 con
rechazo 100%. NEGATIVO en otro caso. Veredicto honesto
(veredicto); parada declarada (parada): no se ajustan cortes,
vocabulario, dim, K, copia, número de palabras derivadas,
rangos, semillas, firma, mezcla ni umbrales tras ver
resultados; semilla 0 se repite una vez para determinismo.
Riesgos: deriva de sinónimos nuevos declarada y detectable
como superficie nueva (no deriva encubierta de nombres
existentes), palabras derivadas frecuentes por diseño de
rangos, firma con vecinos ancla solo, texto cronológico con
deriva interna propia, artefacto de palabras no de bytes, tres
puertas en mundo con ley no implican lenguaje general, sonda
del heredero 10% no es vida mínima demostrada. Siguiente pieza
sin encolar según dónde rompa: deriva encubierta, palabras
raras, o las tres puertas en la semilla larga si la cadena lo
elige.

## Intento 2 (declarado tras el defecto del intento 1, antes de medirlo)

Intento 1 NEGATIVO con defecto de medida declarado: fundir las
96 palabras derivadas en UNK abarata el bpb del ciego y de la
constante (predecir la clase fundida cuesta menos bits que la
palabra concreta; oráculo 0,923 peor que ciego 0,726, imposible
como recuperación). Corrección de medida, misma puerta y mismos
umbrales sin aflojar: se puntúan solo posiciones cuyo token real
está en vocabulario o es superficie derivada (OOV verdadero
excluido de numerador y denominador en selección, validación y
retenido); al ciego y a la constante, la probabilidad de una
superficie nueva concreta es P(UNK)/96, uniforme entre las 96
superficies nuevas. Candidato, barajado, oráculo y todo predicen
la palabra concreta sin división. Además el emparejamiento se
refina iterativamente declarado: tras el mapa ancla inicial, dos
rondas de firma con todos los vecinos traducidos por el mapa
vigente y reasignación Hungarian; el rollback en validación
guarda contra auto-confirmación. Todo lo demás idéntico:
cortes, vocabulario, dim, K, copia, deriva, semillas, brazos,
ablaciones, rechazo y cláusula a cláusula la misma puerta.

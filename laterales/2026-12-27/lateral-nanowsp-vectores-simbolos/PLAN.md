# Lateral nanoWSP vectores + símbolos en un solo artefacto (2026-12-27), puerta antes de medir

Orden de Antonio 2026-12-27 07:22 CET: «Podemos crear ya un nanowsp que
incluya vectores y simbolos ?» / «Intentalo». Fuera de la cadena, sin
tocar la cadena ni la ronda 187, sin commit ni push (sin_push), nada
encolado, repo weights intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio validate_plan
kind='lateral' antes de medir; propuesta de mejora en MCP-PROPUESTA.md
si el uso revela algo. Checkpoint: results.json y artefacto
nanowsp.bin en este scratch. data/nanowsp_key.npz intacto y sin
versionar. No se ejecuta código de terceros.

Hereda, sin reinventar: bloque estilo llama.cpp POSITIVO 6/6 (99,81%
OOD nivel 1, 121 B descripción, embedding+MLP cargan el símbolo);
dos bloques nivel 2 POSITIVO 6/6 (99,76%, 201 B); elaboración símbolo
aprendido POSITIVO 9/9 (99,8%/113 B); escalera POSITIVO 6/6 (185 B);
compilar forma POSITIVO 10/10 (42 B, 90% a 200 experiencias, forma
con desconfianza graduada evita envenenamiento); copia en contexto
con índice POSITIVO en texto retenido (3,335 bpb, índice efímero que
NO viaja); leer datos sin backprop PARCIAL (texto retenido: backprop
MLP 3,67 bpb, copia contexto-8 top512 4,35, conteo orden-1 6,79,
unigrama/constante 4,85, presupuesto 4096 B).

## Pregunta y qué es / qué no es

¿Se pueden unir vectores y símbolos en UN solo artefacto nanoWSP
empaquetado, que viaja en <= 4096 bytes, y medirlo contra texto
retenido? Primario: texto retenido bits/byte. Secundario declarado:
ningún mundo compositivo nuevo en esta lateral (ya medido ayer/hoy);
la comparación compositiva se cita, no se re-mide.
Esto NO es un LLM de verdad: es un modelo de bytes en miniatura sin
entrenamiento clásico (sin backprop), con forma declarada. No
demuestra lenguaje general, ni escala, ni herencia en la semilla.

## Mundo y protocolo

Texto: WSP-LANG.md del repo, 80/20 como en leer-datos: entrenamiento
primer 80%, held-out retenido OOD último 20%, nunca usado para
construir ni ajustar nada. Métrica primaria: bits/byte (bpb) sobre
cada byte retenido predicho desde su contexto previo dentro del
retenido (contexto puede cruzar el corte solo como contexto, igual
para todos los brazos). Semilla 0 para todo lo aleatorio; una corrida
declarada. Validación interna: último 10% del entrenamiento, solo
para elegir pesos de mezcla y escala vectorial de una familia
declarada; después se reconstruyen los componentes con el 100% del
entrenamiento y esos hiperparámetros fijos. Nada ajustado sobre
retenido.

## Artefacto único (forma dada vs contenido descubierto, sin trampas)

Un solo fichero nanowsp.bin empaquetado; los bytes que viajan se
cuentan del fichero real en disco, y la evaluación se hace recargando
el artefacto empaquetado (cuantizado int8), no desde arrays en memoria.
Materializado aparte: tamaño en memoria de arrays float al ejecutar.

Forma dada (declarada): arquitectura de mezcla de cuatro componentes
con desconfianza graduada (pesos de mezcla de la familia simplex paso
0,1 elegidos en validación; la copia solo habla si su contexto exacto
está en el artefacto, con confianza fija declarada 0,85 mezclada con
unigrama); dimensiones declaradas: embedding dim 4, K=16 símbolos,
copia contextos exactos de 6 bytes top-96 del entrenamiento.
Contenido descubierto del entrenamiento (no dado): (a) vectores:
embedding de byte por SVD de la matriz PMI byte->byte siguiente, sin
backprop, cuantizado int8; predicción vectorial bilineal contexto
(media ponderada declarada de los 4 bytes previos, pesos
0,5/0,25/0,15/0,10 de más reciente a más antiguo) contra embedding
del byte candidato más sesgo unigrama; (b) símbolos: códigos de byte
por intercambiabilidad, agrupando bytes por su vector de contexto
(k-means determinista, K=16 declarado, número no descubierto en esta
lateral: límite declarado), escalera nivel 1 símbolo->símbolo y
nivel 2 pareja de símbolos->símbolo (top-2 empaquetado), emisión
byte|símbolo; (c) forma compilada: la mezcla con desconfianza
graduada anterior; (d) copia en contexto DENTRO del presupuesto:
top-96 contextos de 6 bytes con su continuación mayoritaria, viaja
en el artefacto (a diferencia del índice efímero de copia3).
Presupuesto que viaja: <= 4096 bytes en total, contados del fichero.

## Brazos de comparación (igual presupuesto que viaja <= 4096 B)

- completo: candidato, artefacto único vectores+símbolos+forma+copia.
- solo_vectores, solo_simbolos, solo_copia, constante (unigrama):
  cada componente solo, desde el mismo artefacto recargado.
- sin_vectores, sin_simbolos, sin_copia, sin_forma (mezcla uniforme
  declarada en vez de pesos elegidos): ablaciones pieza apagada; los
  pesos restantes se renormalizan sin re-ajustar en retenido.
- control constante: unigrama (ancla 4,85 bpb de leer-datos).
- control revuelto/shuffled: artefacto construido desde entrenamiento
  con bytes barajados (semilla 0), misma forma y presupuesto; debe
  caer cerca del unigrama o peor.
- pesos_aleatorios: embeddings y tablas aleatorios misma forma y
  dispersión; debe caer cerca del unigrama o peor.
- Referencias citadas, no re-medidas: backprop MLP 3,67 bpb,
  copia3 3,335 bpb con índice efímero que no viaja, copia top512
  4,35 bpb.

## Puerta (umbral numérico, declarada antes de medir, no se mueve)

POSITIVO si todo, sobre texto retenido:
1. completo bpb <= 4,20.
2. completo supera al mejor componente solo en >= 0,03 bpb y al
   constante/unigrama en >= 0,50 bpb.
3. Bytes que viajan del artefacto empaquetado <= 4096, contados del
   fichero; métrica secundaria con umbral: materializado declarado
   y <= 65536 B.
4. Ablaciones: sin_vectores y sin_simbolos empeoran >= 0,01 bpb
   frente a completo; sin_copia empeora >= 0,005 bpb (cada pieza
   paga algo dentro del artefacto).
5. Controles: revuelto >= completo + 0,50 bpb; pesos_aleatorios
   >= completo + 0,50 bpb; constante dentro de 0,05 bpb del ancla
   4,85 citada o se declara la diferencia de protocolo.
PARCIAL si completo <= 4,60 bpb y supera al constante en >= 0,25
pero falla alguna cláusula de POSITIVO. NEGATIVO en otro caso.
Veredicto honesto según la puerta literal, sin mover umbrales,
dimensiones ni familia de mezcla tras ver resultados; incidentes se
declaran.

Riesgos: K=16 y dim 4 declarados pueden ser pobres; la copia que
viaja top-96 es mucho más débil que el índice efímero de copia3;
la mezcla puede dar peso casi cero a un componente y la ablación no
empeorar (eso sería el resultado, no un fallo del instrumento);
un solo texto retenido, mismo dominio que el entrenamiento.
Parada: CPU pequeña, minutos.

## Límites declarados de antemano

Aunque cruce, no es un LLM: falta lenguaje general (vocabulario y
composición abierta), escala (dim 4, K=16, 4 KB), herencia en la
semilla (la elaboración en semilla fue NEGATIVO y la acción graduada
sigue sin probarse), y generalización fuera de dominio. Siguiente
pieza se propone con puerta, nada encolado en la cadena.

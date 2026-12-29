# Puente arreglo: coherencia con vida fija (2026-12-29)

**Principal NEGATIVO honesto, corrección POSITIVO 4/4, todo
con MCP** (`validate_plan` 17/17 en ambas puertas antes de
medir, más `server_info` y `round_status` de solo lectura;
ronda 187 intacta, nada encolado, sin push). Determinismo
repetido idéntico salvo cpu_seconds.

## Fácil

Sí, arreglado sin darle más vida. El colapso no era
hambre de frases, era desperdicio: con 600 acciones y 39
frases de categoría, el diseño original solo ataba 39
expresiones exactas («llave», no «llave roja») y solo
aprendía qué admite cada verbo si ya conocía las tres
palabras de la acción. A 800 palabras casi ninguna acción
enseñaba nada: OOD sellado 25,0%.

El arreglo usa las mismas 639 frases de otra manera:
«llave roja» hereda el símbolo de «llave»; cada acción
enseña compatibilidad por hueco; y cada raíz no anclada
hereda su categoría de su firma —con qué verbos aparece—,
comparada con las ~3 raíces ancladas por categoría e
iterada hasta que la asignación se estabiliza (EM
anclado). Resultado a 800 palabras: **OOD 91,97%**
(generación 98,2%, juicio 85,73%) en 157 B que viajan,
frente a 95,74% con vida proporcional, que vivió unas
11 veces más frases (6966 frente a 639). A 200 palabras:
OOD 91,87% en 150 B.

Frases nuevas generadas a 800, nunca vividas, con objeto y
lugar retenidos:

- «La hermana blanca tranquila encuentra la leche en el jardín.»
- «La abuela roja vieja huele la manzana en la biblioteca.»
- «El cocinero rojo alto lee la carta en la casa.»

## Cifras (medias de 10 semillas, vida fija en todos)

600 acciones + 39 frases de categoría = 639 frases en
cada brazo y escala, ni una más.

| Brazo | OOD 200 | OOD 800 | Gen. 800 | Juicio 800 |
|---|---:|---:|---:|---:|
| base_fija (original) | 25,45% | 25,0% | 0,0% | 50,0% |
| raiz (compartir raíz) | 35,19% | 35,32% | 20,4% | 50,23% |
| herencia (firma, prototipo anclas) | 90,60% | 89,77% | 96,7% | 82,83% |
| arreglo_activo (muestreo activo) | 64,25% | 63,39% | 56,33% | 70,45% |
| **herencia_iterada (corrección)** | **91,87%** | **91,97%** | **98,2%** | **85,73%** |
| control_revuelto (iterada) | 32,83% | 31,25% | 0,93% | 61,57% |

Comprensión 100% y rechazo fuera de mundo 100% en el
arreglo en ambas escalas. I = 386,7 a 800 y 393,6 a 200
(OOD menos revuelto por byte × 1000); tabla memorizada
25%. La puerta de la corrección cruzó sus 4 cláusulas:
OOD ≥ 90% en ambas escalas con generación y juicio
≥ 85%, controles ≤ 65%, rechazo ≥ 95% y misma vida con
+67 puntos sobre la base a 800.

## Retorno y corrección, con causa

El principal fue NEGATIVO y queda registrado
(results-principal.json): el muestreo activo —el aprendiz
elige las raíces menos vistas y el mundo responde la frase
lícita— empeoró las cosas (acierto de categoría 44% a
800), porque el verbo respuesta depende de las raíces
acompañantes y confunde la firma de cada raíz. Pedir
palabras no es gratis: la respuesta viene condicionada
por la pregunta. La herencia pasiva se quedó a las
puertas (89,77%, juicio 82,83%, acierto de categoría
74%, unas 9 parejas verbo-categoría falsas). Retorno a
esa herencia y un solo cambio: iterar la clasificación
reestimando la firma de cada categoría con todas las
raíces ponderadas, anclas fijas. Acierto de categoría
74% → 80,5% a 800, parejas falsas 9,2 → 5,3, juicio
82,83% → 85,73%. La organización iterada exprime la
misma vida; no hizo falta vivir más.

El juicio sigue siendo el peldaño débil (85,73% frente a
91,48% con vida proporcional): con ~8 apariciones por
raíz la firma no siempre distingue categorías vecinas, y
parte de las «violaciones» de juicio con verbos que
admiten todo son en realidad frases lícitas que el
aprendiz acierta al aceptar, fuga ya declarada en el
puente grande.

## Límite honesto

Plantillas, nombres de categoría, calificativos y
morfología dados (forma dada); valores, categorías de
raíz y compatibilidades descubiertos de la experiencia
contada, sin gradiente y sin etiquetas nuevas. Las 800
son expresiones de 192 raíces con calificativos, no 800
raíces independientes: compartir raíz es parte del
arreglo y su coste con raíces nuevas queda por medir.
Mundo cerrado, no español abierto ni LLM real. Lo
demostrado: el colapso con vida fija era de organización,
no de vida; con herencia de símbolo iterada la coherencia
se mantiene a 800 palabras viviendo lo mismo que a 50.
Siguiente pieza sin encolar: raíces independientes a gran
escala y categorías sin nombre, si la cadena elige.

# Puente grande: más palabras, misma coherencia (2026-12-29)

**POSITIVO 4/4, todo con MCP** (`validate_plan` 17/17 antes
de medir, más `server_info` y `round_status` de solo
lectura; ronda 187 intacta, nada encolado, sin push).
Determinismo repetido idéntico salvo cpu_seconds.

## Fácil

El puente de 50 palabras crece a 200 y 800 con la misma
forma: cada palabra se ata a su símbolo con una frase de
categoría («La llave es de metal»), las acciones enseñan
qué admite cada verbo y la gramática compone frases nuevas
con pares nunca vividos. Si la vida crece con el
vocabulario, la coherencia se mantiene; si la vida se queda
fija en el presupuesto del puente, rompe.

Frases nuevas a 800 palabras, nunca vividas:

- «El padre bajo bebe la leche en la biblioteca.»
- «El carnero blanco alto mira la carta en el jardín.»
- «La niña amarilla vieja mira la luna en la caja.»

Y a 200: «Las gallinas rápidas miran las llaves en las
bibliotecas.», «Las abuelas lentas esconden las llaves en
las cajas.»

## Cifras (medias de 10 semillas)

Vida proporcional (8 acciones por símbolo, categoría para
cada palabra):

| Palabras | Generación | Juicio | OOD sellado | Barajado | Bytes | I |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 100,0% | 92,33% | 96,17% | 31,56% | 69 | 936,4 |
| 200 | 100,0% | 91,43% | 95,72% | 32,35% | 162 | 391,2 |
| 800 | 100,0% | 91,48% | 95,74% | 32,04% | 537 | 118,6 |

Comprensión 100% y rechazo fuera de mundo 100% en las tres
escalas. La coherencia no cae al crecer; I por byte sí,
porque cada palabra nueva cuesta su atadura y la tarea ya
estaba resuelta: mundo más grande, inteligencia más extensa
y menos concentrada, como en «hasta dónde».

Vida fija (600 acciones y 39 frases de categoría, el
presupuesto del puente, repartido entre más palabras):

| Palabras | Vida/símbolo | OOD sellado |
|---:|---:|---:|
| 50 | 15,0 | 95,37% |
| 200 | 3,33 | 25,63% |
| 800 | 0,78 | 25,0% |

Dónde rompe: no en la organización, en la vida por
símbolo. Con el presupuesto de 50 palabras, a 200 ya casi
ninguna palabra tiene símbolo atado y la generación cae a
1,23%; a 800, a 0%. Crecer exige vida proporcional: una
frase de categoría por palabra y acciones en proporción.

El juicio se queda en ~91,5% por una fuga honesta del
diseño: con verbos que admiten todo (buscar, mirar,
encontrar) algunas «violaciones» de objeto o lugar son en
realidad frases lícitas y el aprendiz acierta al aceptarlas;
la puerta lo contó en contra y aun así cruzó.

## Límite honesto

Plantillas, nombres de categoría, calificativos y
morfología dados (forma dada); valores y compatibilidades
descubiertos de la experiencia. Las 800 son expresiones
compuestas de raíces reales con calificativos («llave
roja»), no 800 raíces independientes: comparten el símbolo
de su raíz, así que el coste real de raíces nuevas queda
por medir. Mundo cerrado, no español abierto ni LLM real.
Lo demostrado: la coherencia escala si la vida por símbolo
se mantiene, y rompe por hambre de experiencia, no por
tamaño. Siguiente pieza sin encolar: raíces independientes
a gran escala y categorías sin nombre, si la cadena elige.

# Puente de palabras con sentido (2026-12-29)

**POSITIVO 4/4, todo con MCP** (`validate_plan` 17/17 antes
de medir, más `server_info` y `round_status` de solo
lectura; ronda 187 intacta, nada encolado, sin push).
Determinismo repetido idéntico salvo cpu_seconds.

## El experimento, fácil

Sin entrenamiento por gradiente: el aprendiz vive frases y
elabora símbolos contando. Primero ata cada palabra a su
símbolo con frases como «La llave es de metal» o «La niña
es una persona» (39 frases), después vive 600 frases de
acción como «El perro pequeño come la sopa en el
escritorio» y aprende qué categorías admite cada verbo y
qué lugares conviven con cada objeto. Un miembro de cada
categoría nunca aparece con cada verbo: para acertar hay
que usar el símbolo, no la pareja memorizada. La gramática
compone con concordancia de género y número.

Frases nuevas generadas, nunca vividas, con pares retenidos:

- «La abuela tranquila bebe la sopa en la mesa.»
- «Las maestras cansadas guardan los quesos en las cocinas.»
- «La perra pequeña come el queso en la mesa.»
- «Las niñas curiosas leen las revistas en las bibliotecas.»
- «La niña tranquila lee la revista en la cocina.»

Sellada con sentido: «El abuelo cansado guarda la moneda
en la cocina.» Sin sentido: «El niño pequeño bebe el queso
en la casa.» Fuera de mundo, rechazada: «El astronauta
repara el cohete en Marte.»

## Cifras (medias de 10 semillas)

| Brazo | Generación | Juicio | OOD sellado |
|---|---:|---:|---:|
| Candidato símbolos+gramática | **100,0%** | **97,25%** | **98,63%** |
| Barajado, mismos 92 B | 0,23% | 51,58% | 25,91% |
| Tabla memorizada | 0,0% | 50,0% | 25,0% |
| Constante | 0,8% | 50,0% | 25,4% |
| Frecuencia sin símbolos | 0,0% | 39,42% | 19,71% |

Comprensión de frase nueva 100%, rechazo fuera de mundo
100%. I = (98,63 − 25,91) / 92 × 1000 = **790,4**; el
léxico español compartido son 322 B aparte, no contados
en I como se declaró en el plan.

El juicio no llega a 100 por una fuga honesta del símbolo:
la sopa es comida y bebida, y al beber sopa el aprendiz
anota «beber admite comida», así que a veces acepta
«bebe el queso». La doble pertenencia contamina la matriz;
es el siguiente arreglo natural, sin encolar.

## Límite honesto

Plantillas, nombres de categoría y morfología dados (forma
dada); valores, géneros y compatibilidades descubiertos de
la experiencia. Mundo miniatura cerrado de 50 palabras, no
español abierto ni LLM real. Lo demostrado: el puente
funciona en pequeño sin gradiente —palabra atada a símbolo,
gramática que compone frases nuevas con sentido, rechazo
de lo de fuera— y los mismos bytes barajados caen a azar.
Siguiente pieza sin encolar: categorías sin nombre,
descubiertas solo por contextos de acción, y símbolo con
duda para la doble pertenencia tipo sopa.

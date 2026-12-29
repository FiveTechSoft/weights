# Frases y relaciones: relacionar, combinar, deducir (2026-12-29)

**POSITIVO 5/5, todo con MCP** (`validate_plan` 17/17 antes de medir,
más `server_info` y `round_status`; ronda 187 intacta, nada
encolado, sin commit ni push). 10 semillas, 200 preguntas
selladas por categoría y semilla, ninguna escrita en la frase,
determinismo repetido exacto. I = (global − revuelto) / bytes × 1000.

| Frase | Bytes | Relacionar | Combinar | Deducir | Lejos | Global | I |
|---|---:|---:|---:|---:|---:|---:|---:|
| F0 | 103 | 0.00% | 21.15% | 14.45% | 49.65% | 11.87% | -110.8 |
| F1 | 640 | 0.00% | 21.15% | 14.45% | 49.65% | 11.87% | -17.8 |
| F2 | 1056 | 100.00% | 100.00% | 14.45% | 49.65% | 71.48% | 45.6 |
| F3 | 1162 | 100.00% | 100.00% | 100.00% | 49.65% | 100.00% | 66.0 |
| F4 | 1570 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 48.8 |
| contraejemplo | 2264 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | -10.3 |
| revuelto | 1162 | 10.20% | 33.95% | 25.70% | 49.65% | 23.28% | 0.0 |

Fácil: nombres solos y datos sueltos no relacionan (0%) ni
deducen (14,45%, azar). Añadir las relaciones verdaderas
«X es progenitor de Y» lleva relacionar y combinar —ciudad u
oficio del progenitor, dato más relación— a 100%, pero deducir
sigue en azar sin reglas escritas. Añadir las reglas —abuelo,
hermano, ancestro— lleva deducir a 100%: abuelos, hermanos y
ancestros nunca escritos se responden exactos. Añadir maestro
y su regla abre lo lejos, maestro indirecto, de 49,65% (azar
sí/no) a 100%. La misma frase con relaciones barajadas, mismos
bytes, cae a 23,28% global; la frase elaborada sin ley, con
casi el doble de bytes que F3, 0%. Rechazo fuera de mundo 100%.

La capacidad no viene de elaborar: viene de cada relación
verdadera y cada regla que implica respuestas no escritas.
I toca techo en F3 porque global ya es 100%; F4 no sube I,
amplía el alcance a una relación más lejana.

## Frases exactas, semilla 0

F0: «Hay personas: Ian, Ivo, Ana, Oma, Ada, Gal, Ira, Nor, Rui, Noa, Uma, Mia, Eli, Leo, Eva, Luz, Zoe, Teo.»

F3 completa: «Hay personas: Ian, Ivo, Ana, Oma, Ada, Gal, Ira, Nor, Rui, Noa, Uma, Mia, Eli, Leo, Eva, Luz, Zoe, Teo. Ian vive en Oslo y es poeta. Ivo vive en Oslo y es juez. Ana vive en Roma y es panadero. Oma vive en Lima y es medico. Ada vive en Oslo y es juez. Gal vive en Lima y es panadero. Ira vive en Roma y es panadero. Nor vive en Roma y es juez. Rui vive en Lima y es panadero. Noa vive en Roma y es juez. Uma vive en Lima y es panadero. Mia vive en Lima y es juez. Eli vive en Roma y es medico. Leo vive en Oslo y es medico. Eva vive en Lima y es poeta. Luz vive en Bern y es panadero. Zoe vive en Lima y es medico. Teo vive en Oslo y es poeta. Ivo es progenitor de Ana. Ana es progenitor de Oma. Ivo es progenitor de Ada. Ivo es progenitor de Gal. Ada es progenitor de Ira. Ana es progenitor de Nor. Gal es progenitor de Rui. Rui es progenitor de Noa. Noa es progenitor de Uma. Rui es progenitor de Mia. Mia es progenitor de Eli. Rui es progenitor de Leo. Rui es progenitor de Eva. Leo es progenitor de Luz. Leo es progenitor de Zoe. Zoe es progenitor de Teo. Reglas: abuelo es el progenitor del progenitor; hermano comparte progenitor; ancestro repite progenitor.»

F4 añade a F3 las aristas de maestro y la regla; completa en
`results.json` (`seed0_phrases`), junto a F1, F2 y el
contraejemplo.

## Límites honestos

Inteligencia definida por nosotros en este mundo con ley, no
de una frase en general. El lector declarado conoce el formato
y solo aplica reglas escritas (forma dada): F2 ya contiene
información de la que un lector más capaz deduciría sin regla
explícita, así que se mide frase más lector, no frase sola.
Las relaciones son verdaderas por construcción, no descubiertas
por la frase. Extrapolar a lenguaje natural libre o a un LLM
real es hipótesis. Siguiente sin encolar: frases con relaciones
que el propio nano descubre y escribe, si la cadena elige.

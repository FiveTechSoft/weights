# Puente desde geometria: palabras atadas a la lapida (2026-12-29)

**POSITIVO 4/4, todo con MCP** (`validate_plan` 17/17 en
PLAN.md antes de medir y 17/17 en PLAN-CORRECCION.md antes
de re-medir; ronda 187 intacta, nada encolado, sin commit
ni push).

Facil: esta vez la estructura no la invente yo. Sale de la
geometria medida de la lapida: centro, dos cadenas de radios
entre raiz de 2 (240 y 205), cuadrado de radio 120 girado
45 grados, estrella de 12 puntos cada quinto con hueco al
sur. 24 palabras espanolas se atan a los 24 nodos (permutadas
por semilla, para que el significado no ayude) y las frases
nacen de relaciones calculadas de las coordenadas: dentro,
comparten radio, vecino, salto de estrella, opuesto, doble
salto y doble radio. I = (sellado% - revuelto%) / bytes
que viajan x 1000.

| Brazo | Bytes | Generacion | Juicio | Sellado OOD | I |
|---|---:|---:|---:|---:|---:|
| Receta geometrica | 12 | 100,0% | 100,0% | **100,0%** | 4974,5 |
| Aprendiz (60 frases vividas) | 35 | 99,97% | 99,87% | **99,92%** | 1703,2 |
| Revuelto (mismos bytes) | 12 | 28,27% | 52,35% | 40,31% | — |
| Tabla memorizada | 1200 | 0,0% | 49,82% | 24,91% | — |
| Constante | — | 0,0% | 50,18% | 25,09% | — |

Medias de 10 semillas; generacion 300 y juicio 600 por
semilla sobre 423 parejas selladas nunca vividas ni
enumeradas en la receta (0 solapes verificado). Rechazo del
hueco sur y de palabra desconocida: 100% en receta y
aprendiz. Determinismo repetido identico salvo cpu_seconds.

El aprendiz no recibe la receta: vive 60 frases base (dentro
entre niveles vecinos, eslabones de mismo radio, vecino y
opuesto en un sentido, saltos, eslabones raiz2) y deduce
las selladas por algebra de relaciones declarada
(transitividad, simetria, composicion). Su unico fallo
sistematico: 1 de 12 dobles saltos cuyo punto intermedio es
el hueco sur —la geometria misma le quita el eslabon—.

Correccion honesta: el principal ya era POSITIVO 4/4
(aprendiz 93,74% OOD, results-principal.json), pero la
auditoria encontro dos defectos de implementacion contra lo
declarado (vecino cerrado transitivamente, 108 falsos
positivos; comparten_radio sin reflexividad, 61 falsos
negativos en dentro). Retorno y correccion con la misma
puerta: el algebra implementa lo declarado y el aprendiz
sube a 99,92%.

Ejemplos sellados (semilla 0; centro=«piedra», cadena A
norte «ojo/viento/casa/mano», estrella norte «jardin»):

- «estrella» esta dentro de «llave».
- «rio» esta dentro de «torre».
- «casa» y «nube» comparten radio.
- «voz» es vecino de «camino».
- «pan» esta al doble de radio que «arbol».
- Rechazadas: «casa» esta al sur. / «astronauta» salta a
  «estrella» en la estrella.

Limite honesto: la receta geometrica, las plantillas y el
algebra se dan (forma dada); las palabras se atan por
nosotros y su significado no aporta nada —con la permutacion
revuelta la misma receta cae a 40,31%—. Mundo miniatura de
24 nodos, no espanol abierto ni LLM real. Lo demostrado:
partiendo de geometria, sin categorias ni frases inventadas,
la estructura sola genera y juzga frases selladas con
sentido relacional, y un aprendiz la recupera casi entera
desde 60 frases. Siguiente pieza sin encolar: descubrir la
receta desde las frases sin darla, si la cadena elige.

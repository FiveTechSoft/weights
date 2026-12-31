# Rubik 2x2 que aprende de sus giros

Ejemplo dinámico del libro (nivel online D: corre en el
navegador, sin backend): `scripts/rubik_dinamico.html`.

El aprendiz no conoce la geometría del cubo. Gira al azar,
vive transiciones de colores y tras cada lote de 100 giros
reescribe sus pesos: las 3 permutaciones de giro (72 bytes)
identificadas por consistencia y 25 pesos heurísticos por
posición ajustados por ridge en fórmula cerrada sobre su
propia exploración. Con ese modelo resuelve mezclas selladas
de 8 giros nunca vividas: 40/40, frente a 0/40 sin vivir y
0/40 con los mismos bytes revueltos.

Honesto: la búsqueda bidireccional que halla la secuencia es
arnés declarado, no vive en los pesos; lo que vive en los
pesos es el modelo del cubo. La heurística lineal sola no
bastó para guiar la búsqueda (17,5-25% sellado en las piezas
previas); el salto vino del modelo exacto + búsqueda exacta.
2x2 no es 3x3.

Probarlo: `python3 examples/rubik_selfplay.py --quick`.

# Correccion 6: 8 familias, punto medio (2026-12-30)

Serie honesta, puerta de PLAN.md nunca movida: principal
12 familias NEGATIVO (ley 39,58%); coseno NEGATIVO
(pureza 62,38%); excepcion confirmada PARCIAL (I 41,1,
ley 37,64%); 6 familias ley/composicion cruzadas
(64,28/63,21%) pero controles 34-46% por salida sesgada;
primitiva mitad modulo controles aun 31-33%; grupos
equilibrados NEGATIVO (pureza 33,52%: las familias
reales son desiguales y forzarlas rompe el codigo).
Retorno al ultimo parcial (correccion 2, 12 familias con
excepcion confirmada) y correccion de una sola cosa: el
punto medio de la escalera.

Cambio unico declarado antes de medir: 8 familias en vez
de 12 (grupo verdadero y grupo del motor k=8, ley modulo
8 con primitiva a mitad del modulo 4*I(xa mod 3 == xb
mod 3), centros 8x16 a 4 bits = 64 B en el presupuesto
de bytes a igual coste). Todo lo demas identico a la
correccion 2: corpus 945 frases reales, semillas,
vocabulario, PPMI+SVD 16, pq4x16 libro int4, excepcion
solo confirmada con ambos z, hechos, brazos, controles
control_revuelto/frecuencia/constante, retenido_ood
sellado, metrica_secundaria pureza con umbral de
metrica secundaria declarado en la clausula 1,
umbral_numerico identico, checkpoint
results-correccion6.json, parada y veredicto honesto.
Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada encolado a la cadena; la
cadena elige. mcp validate_plan kind='lateral' antes de
medir. Riesgos: 8 familias puede quedar entre dos aguas,
pureza insuficiente o controles altos por sesgo de
tamanos; si no cruza, veredicto honesto y el cuello
queda medido entre 6 y 12; la ley depende del grupo del
codigo real, forma declarada; no es espanol abierto.

## Puerta (la misma, no se mueve)

POSITIVO si todo, medias de 10 semillas:
1. enmascarada >= 35%, pureza >= 65%, coste <= 4,5
   B/palabra.
2. nivel 1 >= 55%.
3. hechos >= 95%, excepciones >= 90%, abstencion >= 95%.
4. profundidad 2 >= 50%, profundidad 3 >= 45%.
5. controles <= 20% profundidad 3, <= 22% enmascarada,
   I >= 40 bytes enteros.
PARCIAL si cruzan 1, 3 y 5. NEGATIVO en otro caso.
Determinismo repetido identico salvo cpu_seconds.

# Correccion 3: primitiva gruesa, 6 familias (2026-12-30)

Correccion 2 PARCIAL, puerta de PLAN.md no movida:
clausulas 1, 3 y 5 cruzadas (enmascarada 40,25%, pureza
66,81%, hechos/excepciones/abstencion 100%, I = 41,1 con
649,2 B tras anotar solo excepcion confirmada), ley
37,64% y composicion 37,92/38,10% bajo puerta. El cuello
medido: 12 grupos duros sobre codigo real ruidoso pierden
un tercio de palabras, y la ley paga dos palabras.
Retorno al ultimo mejor (correccion 2) y correccion de
una sola cosa: de lo grueso a lo fino, como la escalera.

Cambio unico declarado antes de medir: 6 familias en vez
de 12 (grupo verdadero y grupo del motor con k-means
k=6, ley modulo 6 con la misma forma y primitiva de
igualdad modulo 3, centros de grupo 6x16 a 4 bits = 48 B
en el presupuesto de bytes a igual coste). Todo lo demas
identico a la correccion 2: corpus 945 frases reales,
semillas, vocabulario, PPMI+SVD 16, pq4x16 libro int4,
excepcion solo confirmada con ambos z, hechos, brazos,
controles control_revuelto/frecuencia/constante,
retenido_ood sellado, metrica_secundaria pureza con
umbral de metrica secundaria declarado en la clausula 1,
umbral_numerico identico en cada clausula, checkpoint
results-correccion3.json, parada y veredicto honesto.
Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada encolado a la cadena; la
cadena elige. mcp validate_plan kind='lateral' antes de
medir. Riesgos: con 6 clases el azar sube a 16,7% y los
controles deben seguir <= 20%; familia gruesa no prueba
la fina de 12; la ley sigue dependiendo del grupo del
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

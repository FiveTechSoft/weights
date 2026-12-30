# Correccion 5: grupos equilibrados (2026-12-30)

Correccion 4, puerta de PLAN.md no movida: clausulas
1-4 cruzadas (enmascarada 39,60%, pureza 80,00%, nivel 1
63,77%, composicion 63,40/62,25%, hechos/excepciones/
abstencion 100%, I = 49,8), clausula 5 no: controles
profundidad 3 revuelto 32,62%, frecuencia 31,60% (> 20%),
constante ya 9,78%. Diagnostico: los 6 grupos reales
tienen tamanos muy desiguales y la ley modulo 6 hereda
ese sesgo en la salida; hasta adivinar la clase frecuente
acierta un tercio. Retorno a la correccion 4 y correccion
de una sola cosa.

Cambio unico declarado antes de medir: asignacion
equilibrada a grupos, capacidad ceil(V/6) por grupo,
palabras asignadas en orden de margen (distancia al
segundo centro menos distancia al mejor, mayor primero),
tanto en el grupo verdadero del codigo real como en el
grupo del motor sobre lo decodificado. Todo lo demas
identico a la correccion 4: corpus 945 frases reales,
semillas, vocabulario, PPMI+SVD 16, pq4x16 libro int4,
6 familias, primitiva 3*I, excepcion solo confirmada,
hechos, brazos, controles control_revuelto/frecuencia/
constante, retenido_ood sellado, presupuesto de bytes a
igual coste, metrica_secundaria pureza con umbral de
metrica secundaria declarado en la clausula 1,
umbral_numerico identico, checkpoint
results-correccion5.json, parada y veredicto honesto.
Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada encolado a la cadena; la
cadena elige. mcp validate_plan kind='lateral' antes de
medir. Riesgos: equilibrar puede bajar la pureza si las
familias reales son desiguales de verdad; si los
controles siguen sobre 20%, veredicto negativo honesto;
6 familias no prueba las 12; la ley depende del grupo
del codigo real, forma declarada; no es espanol abierto.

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

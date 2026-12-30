# Correccion 4: primitiva a mitad del modulo (2026-12-30)

Correccion 3, puerta de PLAN.md no movida: clausulas
1-4 cruzadas (enmascarada 39,65%, pureza 80,00%, nivel 1
64,28%, composicion 64,78/63,21%, hechos/excepciones/
abstencion 100%, I = 49,0), pero clausula 5 no: controles
profundidad 3 revuelto 34,03%, frecuencia 35,60%,
constante 35,85% (> 20%). Diagnostico medido: al bajar a
modulo 6 el termino primitiva 6*I se anulo (6 mod 6 = 0)
y 2*xb+2*z es siempre par, asi la salida quedo sesgada a
la paridad de xa y hasta la constante acierta un tercio.
Defecto de escala de la correccion 3, no del motor.
Retorno a la correccion 3 y correccion de una sola cosa.

Cambio unico declarado antes de medir: coeficiente de la
primitiva a mitad del modulo, 3*I(xa mod 3 == xb mod 3)
en la ley verdadera modulo 6 (en modulo 12 era 6, la
misma mitad). Todo lo demas identico a la correccion 3:
corpus 945 frases reales, semillas, vocabulario,
PPMI+SVD 16, pq4x16 libro int4, 6 familias, excepcion
solo confirmada, hechos, brazos, controles
control_revuelto/frecuencia/constante, retenido_ood
sellado, presupuesto de bytes a igual coste,
metrica_secundaria pureza con umbral de metrica
secundaria declarado en la clausula 1, umbral_numerico
identico, checkpoint results-correccion4.json, parada y
veredicto honesto. Fuera de la cadena, sin_tocar_cadena,
ronda 187 intacta, sin_push, sin commit, nada encolado a
la cadena; la cadena elige. mcp validate_plan
kind='lateral' antes de medir. Riesgos: si la salida
sigue sesgada por tamanos de grupo desiguales, los
controles seguiran sobre 20% y el veredicto sera
negativo honesto; 6 familias no prueba las 12; la ley
depende del grupo del codigo real, forma declarada; no
es espanol abierto todavia.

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

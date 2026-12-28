# Corrección 2 etiquetas mínimas (retorno y corrección)

La corrección 1 (aceptación absoluta >=85%) salió PARCIAL:
biblioteca dentro 99,5-99,9%, fuera final tabla 97,6%, pero
barajado control_revuelto producto 45,4% > nada+5. Causa
diagnosticada: barajar etiquetas conserva su distribución
marginal, y la forma producto tiene salida sesgada; la
silueta de las etiquetas solas identifica la forma verdadera
en ~1/4 de ensayos. Es información real, no fuga: el control
barajado no es nulo para formas con salida no uniforme. No
se mueven puertas anteriores: quedan PARCIAL.

Corrección 2 desde el positivo, declarada antes de medirla:
control nulo de verdad —etiquetas de elección uniformes
independientes 0..11, sin relación ni silueta— con la misma
aceptación absoluta >=85% y rollback a lo heredado. Resto
idéntico a corrección 1: formas dentro/fuera de biblioteca,
96 etiquetas 48+48, 1000 ensayos, ruido 5%, retenido_ood
144 celdas, presupuesto de bytes 544 B que viajan, constante,
rechazo fuera de mundo 100%. Fuera de la cadena,
sin_tocar_cadena, ronda 187 intacta, sin_push, sin commit
ni push, nada_encolado. Nada encolado a la cadena; la cadena
elige. MCP validate_plan kind='lateral' antes de medir.
Checkpoint results-correccion2.json. Presupuesto CPU
segundos: una pasada de formas. Umbral metrica_secundaria:
dolores <= 15/100, supervivencia >= 90%.

Puerta corrección 2, POSITIVO si todo, umbral_numerico:
1. Biblioteca dentro >= 85% en las tres formas.
2. Fuera: vieja y biblioteca < 85%, final tabla <=600 >= 85%.
3. Control uniforme producto <= nada + 5 puntos y constante
   <= 25%.
4. Bytes <= 1536, rechazo 100%, dolores <= 15 biblioteca.
PARCIAL si biblioteca dentro >=85% en dos formas y rechazo
100%. NEGATIVO en otro caso. Veredicto honesto (veredicto).
Parada declarada (parada): no se ajustan control, umbral ni
ensayos tras ver resultados. Riesgos: los del PLAN.md;
biblioteca contiene las formas dentro por construcción; la
silueta marginal como señal queda anotada, no explotada.

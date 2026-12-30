# Corrección comprimir coste por palabra (2026-12-30)

Principal NEGATIVO honesto: la regla de elección declarada
(mayor I entre brazos <= 4,5 B/palabra) eligió pq2x16 con
I = 60,7 pero retenido_ood 39,15%, por debajo del
umbral_numerico 40% de la cláusula 1. Los brazos que sí
mantienen el sellado, pq4x16 (42,05%) y dim8_int4 (40,7%),
quedan en I = 50,7 y 50,8: no cruzan I >= 60. Causa
medida: en pq4x16 el libro compartido int8 de 256 B pesa
casi tanto como los índices de todo el vocabulario
(131,5 × 2 = 263 B); el libro, no el índice, es el lastre.
Base16 recontada en las mismas preguntas: 45,8% sellado,
2120 B medios, I = 15,0, como la pieza anterior.

Retorno y corrección, una sola cosa: el libro de centroides
de pq4x16 viaja a 4 bits por coordenada (128 B en vez de
256 B), decodificando con el libro cuantizado int4. El
candidato de la corrección queda fijado antes de medir,
pq4x16_libro4, sin regla de elección entre brazos; un
brazo secundario pq2x16_libro4 se informa sin puerta.
Misma puerta, sin moverla: candidato retenido_ood >= 40%,
coste efectivo <= 4,5 B/palabra, controles control_revuelto,
frecuencia y constante <= 22%, I >= 60, rechazo >= 95%,
umbral de metrica secundaria en cláusula 4.
Presupuesto de bytes a igual coste: vocabulario × 2 B de
índices + 128 B de libro int4 + 16 B de escala; mismos
bytes control_revuelto. Fuera de la cadena,
sin_tocar_cadena, ronda 187 intacta, sin_push, nada_encolado,
mcp validate_plan kind='lateral' antes de medir, checkpoint
results-correccion.json, parada y riesgos como PLAN.md,
veredicto honesto, brazos y retenido_ood como PLAN.md.

Sin commit ni push por el agente lateral; nada encolado
a la cadena; la cadena elige.

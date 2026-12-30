# Corrección pieza 1 códigos desde frases reales (2026-12-30)

Principal PARCIAL honesto: candidato retenido_ood 46,4%
(cláusula 1 cumple), control_revuelto 14,8%, constante
11,25%, pero frecuencia 23,2% supera el umbral_numerico
22% de la cláusula 2. Causa medida: con vocabulario medio
131,5 palabras, la ventana de candidatas de frecuencia
parecida (±60 rangos) cubre casi todo el vocabulario, así
que «frecuencia parecida» no empareja y el control de
frecuencia gana por diseño de la pregunta, no por código.

Retorno y corrección, una sola cosa: ventana de candidatas
±15 rangos de frecuencia en vez de ±60. Misma puerta, sin
moverla: candidato >= 35%, controles control_revuelto,
frecuencia y constante <= 22%, I > 0, rechazo >= 95%,
umbral de metrica secundaria en cláusula 4. Presupuesto de
bytes a igual coste: vocabulario × 16 + 16, mismos bytes
control_revuelto. Fuera de la cadena, sin_tocar_cadena,
ronda 187 intacta, sin_push, nada_encolado, mcp
validate_plan kind='lateral' antes de medir, checkpoint
results-correccion.json, parada y riesgos como PLAN.md,
veredicto honesto, brazos y retenido_ood como PLAN.md.

Sin commit ni push por el agente lateral; nada encolado
a la cadena; la cadena elige.

# Correccion melodia x100 (retorno y correccion, 2026-12-29)

Principal NEGATIVO honesto registrado en results-principal.json:
candidato 100% retenido_ood sellado, alcance 9984 combinaciones
distintas, 184,9 combinaciones/byte, 277,3x el anterior, pero
control_revuelto 31,02% supera el umbral_numerico 30% de la
clausula 2. Causa medida: motivos de grados concentrados
(0..5 con repeticiones) hacen que permutar los mismos bytes
acierte por distribucion, no por relacion.
Retorno al ultimo positivo y cambio de una sola cosa: motivos
semilla de intervalos amplios, grados repartidos 0..7 sin
concentracion, misma gramatica, mismos bytes que viajan
(receta 54), mismas dimensiones, mismo sellado, mismos brazos:
candidato, control_revuelto mismos bytes permutados, constante
Do, tabla memorizada. Puerta identica a PLAN.md, declarada
antes de remediar, no se mueve: candidato >= 95%
retenido_ood; control_revuelto <= 30% y constante <= 30%;
alcance >= 4000 combinaciones distintas y >= 66,7
combinaciones/byte; I >= 1250; tabla >= 4x bytes y <= 30%;
MIDI valido >= 400 notas y >= 120 s, rechazo 100%.
Veredicto honesto (veredicto): POSITIVO 6/6 si todo cumple,
PARCIAL si clausulas 1, 2 y 3, NEGATIVO en otro caso; el
principal negativo queda registrado, no se borra.
Fuera de la cadena, sin tocar la cadena, ronda 187 intacta,
sin commit ni push, nada encolado, repo weights intacto.
MCP real validate_plan kind='lateral' antes de remediar.
Checkpoint: results.json y results-principal.json.
Presupuesto CPU segundos. Presupuesto de bytes a igual coste
dentro de cada brazo: bytes que viajan contados.
Parada declarada: una correccion; si no cruza, veredicto
honesto y se para. Riesgos: los de PLAN.md; elegir motivos
tras ver el control es correccion declarada, no puerta movida.
metrica_secundaria: dolores por 100 y supervivencia energia
20/+1/-3 sobre retenido final, mas porcentaje en escala;
umbral metrica_secundaria reportado: supervivencia >= 90% y
dolores <= 15/100 y escala >= 95%, sin puerta.

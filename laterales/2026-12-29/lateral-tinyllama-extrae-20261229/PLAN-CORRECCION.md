# Correccion TinyLlama extrae (2026-12-29)

Retorno y correccion antes de ver ningun resultado: la sonda
por log-verosimilitud media de todos los tokens del candidato
exige miles de forwards fp32 en CPU compartida y no termina
en presupuesto. Una sola cosa cambia, la puerta de PLAN.md
no se mueve: la sonda puntua el primer token del candidato
(un forward por prompt, candidatos comparados en el mismo
logit). Colisiones de primer token entre candidatos se
declaran y se cuentan en el informe. Todo lo demas igual:
dominios, vida/sellado retenido_ood, brazos, controles,
control_revuelto, constante, bytes a igual coste,
metrica_secundaria I y alcance/byte, umbral_numerico por
clausula, parada declarada, veredicto honesto, mcp
validate_plan kind='lateral' antes de medir, sin_push,
nada_encolado, sin_tocar_cadena, ronda 187 intacta,
checkpoint results.json, riesgos declarados en PLAN.md.
Presupuesto de bytes a igual coste: regla 8 B, tabla 2 B por
entrada, identicos en control_revuelto. sin_push, sin commit
por el agente lateral. nada_encolado a la cadena.
sin_tocar_cadena: ronda 187 intacta. Umbral_numerico: las
cuatro clausulas de PLAN.md con sus porcentajes.
metrica_secundaria: I y alcance/byte por dominio, umbral de
metrica secundaria declarado en PLAN.md.
Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto.
Umbral_numerico en cada clausula de la puerta: 90%, 15
puntos, 30 puntos, I y alcance/byte declarados.
Nada encolado a la cadena; la cadena elige. Puerta con
umbral numerico: artefacto >= 90% en D1/D4, tabla <=
constante + 15 puntos en D2/D3, control_revuelto <=
artefacto - 30 puntos.

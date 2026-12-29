# Correccion puente geometria (2026-12-29)

Principal POSITIVO 4/4 ya con la puerta de PLAN.md, pero la
auditoria del algebra del aprendiz encontro dos defectos de
implementacion contra lo declarado: vecino se cerro
transitivamente (lo declarado era solo simetria: 108 falsos
positivos) y comparten_radio sin reflexividad perdia pares
dentro al cruzar (61 falsos negativos). Retorno y correccion:
misma puerta, mismos brazos, controles, control_revuelto,
constante, retenido_ood, bytes y presupuesto de bytes a igual
coste, metrica_secundaria con umbral de metrica secundaria
declarado en PLAN.md, checkpoint results.json, parada y
veredicto honesto, riesgos, mcp validate_plan antes de
re-medir, sin_push, nada_encolado, sin_tocar_cadena, ronda
187 intacta, umbral_numerico sin mover. Una sola cosa cambia:
el algebra implementa lo declarado (vecino y opuesto solo
simetricos; comparten_radio reflexiva para componer).
Resultados del principal conservados en results-principal.json.
Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, nada encolado a la
cadena; la cadena elige. Puerta con
umbral_numerico: retenido_ood >= 90%, controles <= 65%,
rechazo >= 95%, 0 solapes, como en PLAN.md.

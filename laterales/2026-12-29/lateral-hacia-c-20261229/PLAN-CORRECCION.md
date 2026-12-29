# Correccion hacia C (2026-12-29)

Principal NEGATIVO honesto: retenido_ood ~7-8% en todas las
escalas, control_revuelto y constante tambien ~7-8%, forma
descubierta 0-20%. Causa medida: defecto de algebra en mi
propagacion — la adyacencia guardaba la formula despejada
al reves (expresaba xa desde xb en la arista a->b). Retorno
al ultimo positivo (puerta MCP 17/17, mundo declarado) y
correccion de una sola cosa: intercambiar las dos formulas
de adyacencia. Misma puerta de PLAN.md sin mover: clausulas
1-5, umbral_numerico identicos, retenido_ood, control_revuelto,
constante, brazos, bytes a igual coste (presupuesto de bytes
a igual coste), metrica_secundaria con umbral de metrica
secundaria declarado, riesgos, parada, veredicto, mcp
validate_plan kind='lateral' antes de re-medir, sin_push,
nada_encolado, sin_tocar_cadena, ronda 187 intacta,
checkpoint results.json (principal en results-principal.json).
Sin commit ni push por el agente lateral; nada encolado a
la cadena, la cadena elige; sin tocar la ronda en curso ni
la cadena.

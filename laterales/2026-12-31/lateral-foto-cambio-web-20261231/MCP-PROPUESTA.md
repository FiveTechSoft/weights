# Propuesta MCP desde el uso (2026-12-31, foto cambio)

Usado de verdad: `validate_plan` kind='lateral' 17/17 antes de construir,
`server_info` y `round_status` de solo lectura (ronda 187 intacta,
siguiente 188).

Lo que el uso reveló: `validate_plan` no distingue una puerta de
«percepción» (que el cambio se aprecie) de una de métrica; la cláusula
visual quedó declarada a mano (cortina, parpadeo, mapa por píxel,
anotaciones) y verificada por presencia de código + ejecución en node,
no por el MCP. Propuesta sin encolar: que `validate_plan` reconozca
cláusulas de comparador visual (antes/después, control placebo visible,
mapa de diferencias) en laterales de demo, para que ninguna demo se
declare positiva sin una forma de ver el cambio de un vistazo.

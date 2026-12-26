# Propuesta MCP desde lateral-elaboracion-semilla (2026-12-26)

Uso real por stdio: round_status (última nota 9.151), server_info y
validate_plan kind='lateral' sobre PLAN.md y sus tres enmiendas:
17/17, missing [] cada vez. Servidor no tocado (árbol ocupado).

Lo que el uso reveló: validate_plan lateral no exige declarar (1) de
dónde salen las cifras base cuando se reutiliza un checkpoint de otra
ronda y cómo se verifica la reproducción cifra a cifra, (2) dosis de
la pieza por mundo (una capa con dosis 0 en la mitad de los mundos
pasó el plan sin que se pidiera contarla), ni (3) enmiendas de
mecanismo tras humo fuera de puerta (semilla de humo, qué se miró y
qué no). Propuesta: perfil lateral 'semilla/cadena' que exija base
reproducida cifra a cifra o desviación declarada, dosis contada por
mundo/brazo, subconjunto exacto de la puerta entera medido (sin
llamarlo puerta entera si falta algo) y registro de enmiendas pre-
puerta con semilla de humo fuera de la puerta.

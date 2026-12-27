# Propuesta MCP (lateral elaboración información nueva, 2026-12-27)

Uso real por stdio: round_status, server_info y
validate_plan kind='lateral' sobre PLAN.md, válido 17/17
(mcp_validate.json), sin tocar el servidor del repo.

Lo que el uso reveló: validate_plan no exige declarar (1) qué
información es nueva frente a la que la base ya elabora y cómo se
comprueba que existe (aquí: diagnóstico prequential sobre la secuencia
de la base, celda acumulativa vs posterior de secuencia), ni (2) la
dosis de la acción de la capa (escrituras/vetos por vida) como métrica
obligatoria cuando la acción modifica estado de la base, ni (3) una
ablación que separe información de acción (misma información, acción
vieja; misma acción, información revuelta). Propuesta: en
validate_plan kind='lateral', cuando el plan declare una capa sobre un
organismo existente, pedir esas tres declaraciones como campos
comprobables (diagnóstico de información, dosis, ablación
información/acción), igual que ya pide control constante, checkpoint
y métrica secundaria.

# Propuesta MCP (lateral acción graduada en la semilla, 2026-12-27)

Uso real por stdio: round_status, server_info y validate_plan
kind='lateral' sobre PLAN.md, válido 17/17 (mcp_validate.json), sin
tocar el servidor del repo.

Lo que el uso reveló: validate_plan no exige declarar la dosis
realizada de una acción graduada (factor medio y pasos bajo umbral
por vida), y aquí fue la clave del negativo: la dosis máxima era
pequeña (0,3) pero la duración saturó (factor medio 0,760, 778,9
pasos bajo 0,9), convirtiendo lo graduado en atenuación permanente.
Tampoco exige un control constante de igual dosis media (aquí factor
fijo 0,85) para separar «graduar según la duda» de «atenuar siempre».
Propuesta: en validate_plan kind='lateral', cuando la acción sea
graduada/proporcional, pedir dosis declarada en magnitud y duración
(media y pasos bajo umbral) y control constante de dosis media
equivalente, como ya pide control constante y métrica secundaria.

# Propuesta MCP desde esta lateral (sin tocar el servidor)

Uso real por stdio: round_status, server_info y validate_plan
kind='lateral' sobre PLAN.md, 17/17 antes de medir y otra vez tras
la enmienda pre-puerta de la acción (bonus aditivo -> reescalado),
también 17/17 (mcp_validate.json).

Lo que el uso revela: validate_plan no distingue una enmienda
declarada antes de medir (humo fuera de puerta, puerta intacta) de
un cambio de puerta tras ver resultados. Propuesta: perfil opt-in
'enmienda' que exija declarar en el plan qué cambió, qué no cambió
(puerta, umbrales, parámetros), con qué evidencia fuera de puerta se
decidió y revalidación posterior; y que validate_plan avise si el
texto contiene 'enmienda' sin esas cuatro piezas. También: exigir
declarar la escala de la acción frente a la señal existente de la
base (aditiva que duplica vs sustitutiva de igual escala), porque
saturar el argmax ya apareció como causa en varias laterales de la
semilla y el plan puede declararlo sin que el validador lo pida.

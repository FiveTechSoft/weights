# MCP — uso y propuesta (lateral movilidad ángulo, 2026-12-31)

Uso real: `validate_plan` kind='lateral' sobre PLAN.md por
stdio con el venv del workspace antes de construir (17/17,
sin faltantes), más `server_info` y `round_status` de solo
lectura (última ronda 187, siguiente 188, consistente).
Evidencia en `mcp_validate.json`.

Fricción observada: ninguna nueva en este lateral; se
reutilizó la plantilla de declaraciones del lateral de
calles y pasó a la primera. Sigue vigente la propuesta de
ese lateral: que `validate_plan` devuelva la plantilla
mínima de declaraciones para laterales web/escena o acepte
sinónimos («sellado» por retenido_ood). Sin encolar:
candidato para cuando la cadena lo elija.

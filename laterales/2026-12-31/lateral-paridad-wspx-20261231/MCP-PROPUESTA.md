# Propuesta MCP desde paridad wspx (sin encolar)

Usado de verdad: `validate_plan` kind='lateral' 17/17 antes de
construir, `server_info`, `round_status` (ronda 187, nota 9.151).
El MCP confirmó el estado; la construcción fue CLI/pip/VCS/UI.

Mejoras que el uso revela, candidatas con puerta, nada encolado:

1. Herramientas `weight_vcs_log/diff/checkout` en el servidor MCP
   envolviendo `engine/weight_vcs.py`, para que un agente versione
   sin salir del MCP. Puerta: commit+diff por stdio en fixture,
   conflicto de merge devuelto como error estructurado.
2. `agent_grep(pattern, model)` MCP espejo del CLI, misma salida
   JSON. Puerta: paridad byte a byte CLI vs MCP en fixture.
3. `server_info` debería anunciar entry points y versión del
   paquete (`engine.__version__`) para diagnosticar instalaciones
   pip viejas. Puerta: campo nuevo sin romper contrato `ok`.

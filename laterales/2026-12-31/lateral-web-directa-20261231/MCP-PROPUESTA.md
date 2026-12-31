# MCP propuesta (web directa, 2026-12-31)

Usado de verdad: validate_plan kind='lateral' 17/17 antes de
montar, server_info y round_status de solo lectura, por stdio
contra engine/wsplang_mcp_server.py (evidencia mcp_validate.json).

Propuesta: una herramienta `staging_manifest` de solo lectura
que, dado un directorio staging y su paths-nul, devuelva
conteo, bytes, identidad SHA-256 contra fuentes declaradas y
ausencia de rutas prohibidas (workflows, tests hash,
data/nanowsp_key.npz), sin ejecutar codigo del staging. Hoy
esa verificacion se hace con scripts sueltos en cada lateral.

# Propuesta MCP (uso real 2026-12-28)

validate_plan lateral 17/17 antes de medir; server_info y
round_status solo lectura (ronda 187, spec 9.151).
Fricción hallada: `compile_program` del MCP usa CLI `--plan`,
que devuelve exit 0 con programa inválido, y `_run` marca
ok=True: el MCP certifica planes inválidos. Corrección en
wsplang.py --plan lo arregla en origen; además compile_program
debería devolver `valid` como check_program y no solo ok.
Propuesta herramienta: `op_registry_audit` — inventarios
OPS_ALLOWED/IMPLEMENTED/HANDLERS/esquemas y discrepancias,
para que una auditoría externa se verifique en una llamada.

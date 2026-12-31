# Propuesta MCP (lateral rubik 3x3)

Uso real: validate_plan kind='lateral' 17/17 antes de medir,
server_info y round_status de solo lectura (mcp_validate.json).
Friccion observada: ninguna nueva; el servidor exige el venv
del workspace (ya anotado en laterales previos).
Propuesta: una herramienta `verify_page_core` que compruebe
que el nucleo embebido en una pagina dinamica es byte-identico
al nucleo verificado en node (hash), para no repetir el
chequeo a mano en cada lateral de juegos.

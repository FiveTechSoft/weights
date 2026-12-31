# Propuesta MCP (lateral ajedrez realista, 2026-12-31)

Uso real: validate_plan kind='lateral' 17/17 antes de
construir, server_info y round_status de solo lectura
(mcp_validate.json). Sin friccion nueva: la puerta visual
(piezas reconocibles) se verifico por siluetas fuera del MCP.

Propuesta sin encolar: herramienta `check_page_core` que
extraiga el nucleo entre CORE-BEGIN/END de una pagina del
libro, lo ejecute sellado y devuelva hash, ilegales y
distancia de pesos, para que «lo que se ve es lo que se mide»
sea una llamada MCP y no un verify.js por lateral.

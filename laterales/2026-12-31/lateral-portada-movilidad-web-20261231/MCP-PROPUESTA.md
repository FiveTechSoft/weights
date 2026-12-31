# Propuesta MCP (uso real, 2026-12-31)

validate_plan 17/17 sin fricción. Fricción observada: no hay
herramienta MCP para comprobar que un bloque de portada
reutiliza una página ya embebida sin duplicarla; se verificó
por hash en verify.js. Propuesta sin encolar: check_embed
que compare hash de página embebida antes/después de un
cambio de portada.

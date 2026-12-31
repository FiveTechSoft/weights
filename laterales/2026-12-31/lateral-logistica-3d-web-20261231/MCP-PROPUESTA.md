# Propuesta MCP (desde el uso real en este lateral)

Uso: `validate_plan` kind=lateral 17/17 antes de construir,
`server_info` y `round_status` de solo lectura, por stdio con
el venv del workspace (con el python3 del sistema el servidor
muere al importar `mcp` y el cliente solo ve BrokenPipe:
friccion ya anotada en laterales anteriores).

Propuesta sin encolar: una herramienta `check_page_core` que,
dada una pagina HTML del libro y un core de referencia,
extraiga el bloque entre marcadores CORE-BEGIN/CORE-END,
compare hashes y corra el sellado en node devolviendo las
cifras. Hoy cada lateral reimplementa `verify.js` a mano;
la herramienta haria la comprobacion «la calidad no maquilla
las cifras» de un solo toque y con la misma puerta siempre.

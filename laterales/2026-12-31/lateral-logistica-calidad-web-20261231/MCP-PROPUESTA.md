# MCP — fricción y propuesta (lateral logística calidad, 2026-12-31)

Uso real: `validate_plan` kind='lateral' 17/17 antes de construir,
`server_info` y `round_status` de solo lectura, servidor lanzado con
el venv del workspace (con el python3 del sistema muere al importar
`mcp` y el cliente solo ve BrokenPipe; fricción ya conocida).

Propuesta sin encolar: una herramienta `check_web_page` en el MCP
que valide páginas de ejemplo (sin red salvo GitHub, núcleo entre
marcadores idéntico a su referencia, frase/slogan, demo en marcha)
y devuelva el veredicto de puerta; hoy cada lateral reescribe ese
`verify.js` a mano. Nada encolado; la cadena elige.

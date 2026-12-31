# Propuesta MCP (lateral ajedrez tablero completo, 2026-12-31)

Uso real: validate_plan 17/17 antes de construir, server_info y
round_status de solo lectura. Mejora propuesta desde el uso:
una herramienta `check_page_geometry` que, dada una pagina de
ejemplo con proyeccion declarada, verifique que los elementos
clave (tablero, escena) caben en el lienzo con margen y con
contraste minimo, para cazar recortes como el de este tablero
antes de publicar. Sin encolar: la cadena elige.

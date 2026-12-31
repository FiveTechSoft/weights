# Propuesta MCP (lateral ajedrez casillas, 2026-12-31)

Uso real: validate_plan 17/17 antes de construir, server_info y
round_status de solo lectura. Mejora propuesta desde el uso:
una herramienta `check_board_colors` que, dada una pagina de
tablero, verifique paridad de esquinas (a1 oscura, h1 clara),
conteo 32/32 y contraste minimo claro/oscuro y oscura/marco,
para cazar casillas mal coloreadas antes de publicar. Sin
encolar: la cadena elige.

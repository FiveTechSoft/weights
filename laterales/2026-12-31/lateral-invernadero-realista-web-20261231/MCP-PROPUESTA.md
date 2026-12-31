# Propuesta MCP (desde uso real, lateral invernadero realista 2026-12-31)

- `validate_plan` 17/17 a la primera con el plan lateral
  estándar; `server_info` y `round_status` consistentes
  (ronda 187, siguiente 188). Sin fricción nueva.
- Fricción conocida que se repite: lanzar el servidor con el
  python3 del sistema muere al importar `mcp` y el cliente
  solo ve BrokenPipe; hay que usar el venv del workspace.
- Útil a futuro: herramienta `check_page` que extraiga el
  núcleo entre marcadores CORE-BEGIN/CORE-END de una página
  del libro, lo compare por hash con el núcleo medido y
  ejecute la escena con stub contando frames/operaciones,
  para no reescribir ese verificador en cada lateral web.

# Propuesta MCP (desde uso real, lateral Agrotech 3D 2026-12-31)

- `validate_plan` 17/17 funcionó a la primera con el plan
  lateral estándar; sin fricción nueva.
- Fricción conocida que se repite: lanzar el servidor con el
  python3 del sistema muere al importar `mcp` y el cliente
  solo ve BrokenPipe; hay que usar el venv del workspace.
  Propuesta: que `server_info`/arranque fallen con un mensaje
  claro de intérprete, o documentar el venv en la cabecera
  del servidor.
- Útil a futuro: una herramienta `check_page` que extraiga el
  núcleo entre marcadores CORE-BEGIN/CORE-END de una página
  del libro y lo compare por hash con el núcleo medido, para
  no reescribir ese verificador en cada lateral web.

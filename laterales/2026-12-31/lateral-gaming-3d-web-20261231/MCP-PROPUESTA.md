# Propuesta MCP (desde el uso real en este lateral)

- Fricción repetida: con el python3 del sistema el servidor MCP
  muere al importar (`ModuleNotFoundError: mcp`) y el cliente
  solo ve BrokenPipe; hay que lanzarlo con el venv del
  workspace. Propuesta: el servidor debería imprimir un error
  JSON-RPC legible en stdout antes de morir, o un lanzador
  `wsplang-mcp` que elija el intérprete correcto.
- `validate_plan` funcionó 17/17 a la primera con la plantilla
  de laterales de calidad; sin fricción nueva en esta pieza.

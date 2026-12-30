# Propuesta MCP desde auditoría cierre 1.0 (2026-12-30)

- `compile_program` no debe marcar ok por returncode del CLI
  `--plan` sin mirar `errors`: tras el parche auditoría,
  test de contrato MCP con programa inválido debe dar error.
- `server_info` debería declarar versión engine/spec/pyproject
  juntas: hoy 1.0.0/1.0.0/0.8.3 y nadie lo ve de un vistazo.
- Aplicar el parche verificado 2026-12-26 (perfiles, error
  limpio `wsp_stats('*')`) al cerrar la 187, con su suite.
Sin tocar repo en esta lateral; nada encolado.

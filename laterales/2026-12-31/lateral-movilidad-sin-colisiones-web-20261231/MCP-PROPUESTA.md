# Propuesta MCP (desde el uso en este lateral)

Sin fricción nueva: `validate_plan` kind='lateral' validó el
plan 17/17 antes de construir, con `server_info` y
`round_status` de solo lectura (ronda 187, siguiente 188,
consistente). Se reutiliza la nota de laterales anteriores:
lanzar el servidor con el venv del workspace, porque con el
python3 del sistema muere al importar y el cliente solo ve
BrokenPipe. Propuesta ya registrada: que `validate_plan`
acepte también el hash esperado del núcleo para detectar
cambios de nombre en comentarios sin marcar el núcleo como
distinto.

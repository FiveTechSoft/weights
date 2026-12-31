# Propuesta MCP desde el uso (lateral Go 64x64, 2026-12-31)

Uso real: validate_plan kind='lateral' 17/17 antes de medir
sobre PLAN.md, server_info y round_status de solo lectura.
Sin fricción nueva en el servidor (lanzado con el venv del
workspace, como ya estaba anotado).

Mejora que el uso revela: las páginas dinámicas incrustan un
núcleo JS entre marcadores CORE-BEGIN/CORE-END y la vista
previa embebe las páginas en base64; hoy la identidad
página==núcleo verificado y preview==página se comprueba con
scripts propios de cada lateral. Una herramienta MCP
`check_embedded_core` (hash del núcleo incrustado contra el
fichero fuente y de la página embebida contra su parche)
haría esa verificación reutilizable y auditable en cada
lateral web, sin copiar el script. Candidata sin encolar;
entra solo si la cadena la elige o Antonio la lanza.

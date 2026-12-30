# Propuesta MCP desde lenguaje integrado (2026-12-30)

Uso real: `validate_plan` kind='lateral' 17/17 antes de
medir, mas `server_info` y `round_status` de solo lectura.
Sin friccion nueva: el servidor se lanza con el venv del
workspace, como ya estaba anotado.

Propuesta, sin encolar: una herramienta de solo lectura
`artefacto_bytes` que reciba el desglose de un artefacto
(indices, libro, escala, centros, tablas) y devuelva el
total entero y el coste efectivo por palabra, para que
«bytes enteros» no dependa de la aritmetica de cada
lateral. Puerta si la cadena elige: total identico al
desglose manual en los laterales ya preservados y error
limpio ante desglose incompleto.

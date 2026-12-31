# Mejora propuesta desde el uso del MCP (2026-12-31)

`validate_plan` aprobo el plan anterior (17/17) y aun asi la
puerta verifico colores declarados, no pintados, y el fallo
paso. Propuesta: que `validate_plan` en laterales web exija
una clausula de verificacion sobre la salida renderizada
(muestreo de pixeles o de rellenos en orden de pintado), no
solo sobre constantes declaradas en la pagina.

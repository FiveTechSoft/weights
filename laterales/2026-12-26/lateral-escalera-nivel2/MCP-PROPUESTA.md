# Propuesta MCP desde lateral escalera nivel 2 (2026-12-26)

Uso real: `validate_plan kind='lateral'` por stdio sobre PLAN.md,
17/17 antes de medir. Servidor no tocado (repo ocupado / fuera de la
cadena).

Qué reveló el uso: validate_plan lateral no exige declarar (a) ablación
por nivel/capa cuando la pieza es una escalera (quitar nivel 1 / quitar
nivel 2), (b) held-out de no-regresión del nivel inferior cuando se
añade un nivel superior, (c) que el held-out superior incluya
componentes nunca vividos en el nivel inferior (si no, memorizar el
nivel inferior basta y la escalera no se prueba), ni (d) bytes por brazo
frente a presupuesto cuando la tabla base ya lo supera (A: 4215 > 4096).

Propuesta: perfil opcional `escalera`/`capas` en validate_plan lateral
que exija ablación por capa, no-regresión del nivel inferior, novedad de
componentes en el held-out superior y bytes de la base frente a
presupuesto. En la línea del parche MCP ya verificado el 2026-12-26
(perfiles por tipo de lateral), sin tocar el servidor desde esta lateral.

# Propuesta MCP desde lateral-qwen4-extrae (2026-12-29)

Servidor no tocado. Lo que reveló el uso real en esta lateral:

1. `validate_plan kind='lateral'` no exige declarar qué modelo hay
   realmente disponible local frente al pedido (se pidió Qwen4, había
   Qwen2.5-0.5B): una cláusula «modelo disponible declarado» evitaría
   atribuir medidas al modelo equivocado.
2. No exige que el control revuelto destruya la estructura sin
   filtrar el tipo de respuesta: barajar vectores entre relaciones
   con candidatos del tipo B dio 35,4% y rompió la puerta por diseño
   del control, no por el artefacto. Pedir «revuelto de los mismos
   bytes» literal (permutar asignación) como control primario.
3. En laterales de extracción no exige declarar vocabulario cerrado
   frente a abierto ni cómo entra una palabra nueva sin el modelo:
   es el límite que decide si lo extraído se autoextiende.

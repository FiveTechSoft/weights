# Propuesta MCP desde lateral códigos por capas reales (2026-12-26)

Uso real por stdio: `validate_plan kind='lateral'` 17/17 (tras añadir
checkpoint y umbral de métrica secundaria que el MCP exigió),
`model_summary` y `model_diff` sobre Qwen2.5-0.5B. Servidor no tocado
(árbol ocupado por la ronda 187); propuesta para aplicar al cerrar.

Lo que el uso reveló que `validate_plan` lateral no exige en laterales
sobre modelos reales:

1. Anti-circularidad: declarar que las etiquetas/alias se definieron
   sin mirar activaciones ni salidas del modelo medido, y qué datos
   son held-out respecto a esa definición.
2. Control de forma sin contenido: misma arquitectura con pesos
   aleatorios (o barajados por capa), para separar forma de contenido
   aprendido.
3. Curva frente a punto: si la afirmación es sobre capas/niveles,
   exigir la curva completa y declarar antes qué tramo es «bajo» y
   cuál «alto» (aquí el pico estaba en capas medias y la cima caía;
   un punto único habría mentido en cualquier dirección).
4. Qué parte es forma dada y qué parte contenido leído, y si el
   artefacto externo se ejecuta o solo se lee (ya propuesto en
   lateral-llamacpp-camino; esta lateral lo confirma).

Perfil sugerido `modelo-real` combinable con los perfiles ya
propuestos en lateral-mcp-looped, con esas cuatro comprobaciones.

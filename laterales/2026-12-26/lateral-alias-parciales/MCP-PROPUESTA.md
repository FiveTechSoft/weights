# Propuesta MCP desde lateral alias parciales (2026-12-26)

Uso real: `validate_plan kind='lateral'` por stdio sobre PLAN.md antes
de medir, 17/17 (`mcp_validate.json`). Servidor no tocado (repo ocupado
por la ronda 187; propuesta solo en scratch).

Lo que el uso reveló que validate_plan lateral aún no exige:

1. **Curva de degradación, no un punto**: cuando la pregunta es «¿degrada
   con gracia o colapsa?», exigir niveles declarados del eje de
   dificultad y accuracy por nivel, no solo el nivel favorable.
2. **Techo oráculo en mundos estocásticos**: si la clase verdadera es
   una distribución, exigir declarar el techo alcanzable (clase modal)
   y medir la distancia al techo, para no confundir ambigüedad
   irreducible con fallo del aprendiz.
3. **Mínimo por semilla junto a la media**: aquí la media C2 85,6%
   escondía semillas en 55,8% (óptimos locales EM); exigir mín o
   percentiles cuando el método tiene optimización no convexa.
4. **Reinicios/inicialización de métodos iterativos**: declarar
   inicialización, reinicios y criterio de selección antes de medir,
   y ablación que separe cada aportación (suave vs duro, contexto vs
   sin contexto) cuando la pieza nueva combina dos mecanismos.
5. **Bytes del artefacto degradado**: el símbolo duro pasó de 113 B a
   1052 B al fragmentarse; exigir bytes por nivel, no solo en el nivel
   ancla donde la pieza luce.

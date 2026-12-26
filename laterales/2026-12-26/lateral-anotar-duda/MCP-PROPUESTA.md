# Propuesta MCP desde lateral anotar la duda (2026-12-26)

Uso real: `validate_plan kind='lateral'` por stdio sobre PLAN.md antes
de medir, 17/17, y revalidado 17/17 tras la enmienda de instrumento
(`mcp_validate.json`). Servidor no tocado (repo ocupado por la ronda
187; propuesta solo en scratch).

Lo que el uso reveló que validate_plan lateral aún no exige:

1. **Eje de recursos declarado**: cuando la pregunta es «¿lo compra
   la inferencia o la vida?», exigir curva experiencias x dificultad
   y ablación a igual vida frente a vida larga con base, no un punto.
2. **Presupuesto CPU de la inferencia**: declarar coste por ajuste y
   total, separado de experiencias; aquí la inferencia fuerte costó
   ~2–3x CPU y el total rozó el presupuesto declarado.
3. **Enmiendas de instrumento antes de medir**: registrar qué se
   enmendó, con qué evidencia (verosimilitud de vida, sin held-out) y
   revalidación, para distinguir corrección de instrumento de ajuste
   tras ver resultados.
4. **Parámetros críticos de métodos iterativos**: el recocido con
   beta desde 0,6 colapsaba a uniforme (beta crítico ~0,7); exigir
   declarar calendario completo y prueba de cordura sobre datos de
   vida antes de la medición.
5. **Distancia al techo por celda**: en mundos estocásticos, accuracy
   sin techo oráculo por celda esconde si queda señal por identificar.

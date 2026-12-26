# Propuesta MCP desde lateral looped-organismo (2026-12-26)

Uso real: `validate_plan kind='lateral'` por stdio sobre PLAN.md, 17/17
válido antes de medir (`mcp_validate.json`). El plan validado contenía tres
defectos que la validación no vio y que la medida destapó:

1. **Umbral sobre el techo del mundo.** Comidas ≥60 en 100 episodios donde
   solo ~50 % alimentan: imposible hasta para el oráculo. validate_plan
   debería exigir declarar el techo/oráculo de cada métrica con umbral
   (o la fracción del techo que se exige), no solo que haya un número.
2. **Aritmética de bytes sin comprobar.** Declaré ≤156 B y las matrices
   reales daban 36 no nulos × 4 + 16 = 160 B. Exigir la cuenta explícita
   (no nulos × bytes/no nulo + cabecera = total) y, si el plan trae los
   factores, verificar la multiplicación; distinguir bytes que viajan de
   materializados y de estado por episodio, que aquí difieren 160 vs
   1.640 vs 18.504 B.
3. **Definición de «resuelto» vacua.** Semillas resueltas incluía la
   cláusula imposible, así que controles y bases salían 0 % sin atribuir.
   Exigir que cada subcláusula de una definición compuesta sea alcanzable
   por separado (techo declarado por subcláusula, como en 1).

Además, para laterales looped/escritas no exige: (4) bucles hasta punto
fijo y diferencia a 2x/4x bucles; (5) si la ley viene conocida y escrita o
se aprende (regla sin trampas de la semilla); (6) coste de ejecución por
bucle y si se usa gather tras verificar atención completa; (7) que la base
a igual bytes sea la forma fuerte del store (cuota por sufijo casi igualó
al looped en comidas: una base débil habría inflado el veredicto).

Observación de sesión: en el mismo stdio, tras validate_plan pedí
server_info y no llegó respuesta antes de cerrar la entrada (solo constan
initialize y validate_plan en mcp_validate.json). Puede ser cierre
prematuro del cliente; verificar si server_info responde en sesión
persistente antes de darlo por fallo.

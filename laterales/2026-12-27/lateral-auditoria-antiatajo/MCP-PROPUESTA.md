# MCP: uso y propuesta (lateral auditoría anti-atajo, 2026-12-27)

Uso real: servidor del repo por stdio, `validate_plan kind='lateral'`
sobre PLAN.md antes de medir -> válido 17/17, sin faltas
(`mcp_validate.json`). Servidor no tocado.

Qué reveló el uso: la validación lateral comprueba presencia de
puerta/controles/bytes/umbrales, pero no exige declarar (a) la
distribución de roles en la vida frente al retenido (aquí la vida con
roles fijos era la cláusula que falló, y el plan solo la declaró por
disciplina propia), (b) un control memorizador con su cifra en rol,
sin el cual «cae a azar intercambiado» no desenmascara nada, (c) la
cobertura de claves del artefacto en el retenido (el 70,24% en rol era
escasez de claves singleton, no fallo del símbolo; sin declararlo se
lee como atajo), ni (d) qué estructura extra rescata cada variante
(simetría transpuesta declarada frente a descubierta).

Propuesta (para aplicar cuando el árbol esté libre, con tests):
perfil lateral opt-in `antiatajo` en la línea del parche MCP del
2026-12-26, con agujas para «roles en vida / roles intercambiados»,
«memorizador» con cifra en rol, «cobertura de claves» y «estructura
extra declarada» por variante. Sin tocar el servidor en esta lateral.

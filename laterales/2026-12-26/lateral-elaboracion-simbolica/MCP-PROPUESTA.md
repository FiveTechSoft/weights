# MCP: uso y propuesta (lateral elaboración simbólica, 2026-12-26)

Uso real: servidor del repo por stdio, `validate_plan kind='lateral'`
sobre PLAN.md antes de medir -> válido 17/17, sin faltas
(`mcp_validate.json`). Árbol ocupado por la ronda 187: servidor no
tocado.

Qué reveló el uso: la validación lateral comprueba presencia de
puerta/controles/bytes/umbrales, pero no exige declarar (a) qué
estructura de arquitectura se le da al aprendiz frente a qué descubre
viviendo — la frontera anti-trampas de Antonio — ni (b) ablación por
capa cuando la pieza se vende como «capas», ni (c) que el brazo base
no degenere a constante por construcción en el held-out (aquí A =
constante cifra a cifra, declarado en el informe, pero el plan no
estaba obligado a decirlo).

Propuesta (para aplicar cuando el árbol esté libre, con tests):
checks laterales opcionales por perfil, en la línea del parche MCP
del 2026-12-26: perfil `elaboracion` con agujas para «estructura
dada» / «descubre viviendo», «ablación por capa» y «base no degenera»
o su declaración explícita. Sin tocar el servidor en esta lateral.

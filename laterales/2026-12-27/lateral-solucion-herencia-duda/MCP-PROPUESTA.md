# Propuesta MCP (lateral herencia con duda, 2026-12-27)

Uso real por stdio antes de medir: `round_status`, `server_info` y
`validate_plan kind='lateral'` 17/17 sobre `PLAN.md`
(`mcp_validate.json`). Servidor sin tocar.

Lo que el uso revela: `validate_plan` no distingue dónde actúa la
pieza (nacimiento/herencia frente a decisión adulta) ni exige
declarar qué brazos no reciben la pieza por construcción. En esta
lateral fresh no hereda y la pieza no entra; la puerta lo declara y
exige reproducción cifra a cifra, pero un plan que lo omitiera
validaría igual y podría celebrar o lamentar un fresh movido por
error de envoltura. Propuesta: perfil opt-in `herencia` en
`validate_plan` que exija (1) declarar el punto de actuación
(nacimiento, herencia, decisión, cuentas), (2) declarar brazos sin
pieza por construcción con su control de reproducción exacta, y
(3) declarar si la pieza añade bytes o reescribe bytes ya heredados,
con el máximo contado del artefacto tras la reescritura.

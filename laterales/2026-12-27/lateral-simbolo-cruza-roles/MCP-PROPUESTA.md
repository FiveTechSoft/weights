# MCP: uso y propuesta (lateral símbolo que cruza roles, 2026-12-27)

Uso real: servidor del repo por stdio, `validate_plan kind='lateral'`
sobre PLAN.md antes de medir -> válido 17/17, sin faltas
(`mcp_validate.json`). Servidor no tocado.

Qué reveló el uso: la validación no exige declarar (a) qué parte de
la vida se gasta en sondas de estructura frente a memoria, ni si las
sondas entran o no en el artefacto —aquí esa elección separaba
«simetría descubierta» de «memoria RxL directa» y solo la declaró la
disciplina propia—, (b) un mundo control donde la estructura
candidata sea falsa (ley asimétrica) con umbral de desconfianza,
sin el cual «descubre la simetría» podría ser transponer siempre,
(c) bytes por brazo con tolerancia, no solo presupuesto global: la
cláusula que falló fue +6 B entre brazos, invisible para un techo
4096, ni (d) la forma candidata dada frente a lo descubierto.

Propuesta (cuando el árbol esté libre, con tests): perfil lateral
opt-in `estructura-descubierta` con agujas para «sondas contadas en
la vida», «mundo donde la estructura es falsa», «desconfianza» con
umbral numérico y «bytes por brazo». Sin tocar el servidor aquí.

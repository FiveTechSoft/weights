# MCP: uso y propuesta (movilidad calidad web, 2026-12-31)

Uso real: `validate_plan` kind='lateral' 17/17 sobre PLAN.md
antes de construir, más `server_info` y `round_status` de
solo lectura (evidencia en `mcp_validate.json`). Sin fricción
nueva: el servidor se lanzó con el venv del workspace, como
ya constaba.

Propuesta de mejora nacida del uso: una herramienta
`check_page_quality` (o extensión de `check_program`) que, dada
una página de ejemplo `.html`, verifique sin navegador:
marcadores de calidad presentes, núcleo entre
CORE-BEGIN/CORE-END con hash y cifras selladas en node,
vértices/frame y ms/frame con GL simulado, y ausencia de red.
Hoy eso vive en `verify.js` de cada lateral, copiado a mano;
en el MCP sería una sola llamada reutilizable por todas las
páginas vivas (juegos 3D, pilotos, paridad) y evitaría que una
página lenta o con el núcleo alterado llegue a la web.

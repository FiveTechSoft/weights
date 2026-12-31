# Propuesta MCP (musica viva web, 2026-12-31)

Sin encolar. El MCP valido el plan 17/17 antes de medir y no hizo
falta ninguna herramienta nueva. Propuesta que deja el uso: una
herramienta `verify_web_example` que, dado un ejemplo del libro
web con nucleo JS extraible, lo ejecute fuera del navegador sobre
casos sellados y devuelva la evidencia (hash del nucleo, acierto,
controles, determinismo), para que cada pagina dinamica declare
«lo que se ve es lo que se midio» sin verificacion a mano. En esta
pieza el nucleo JS y el Python dieron cifras identicas porque
comparten RNG y algoritmo; esa igualdad tambien podria declararla
la herramienta.

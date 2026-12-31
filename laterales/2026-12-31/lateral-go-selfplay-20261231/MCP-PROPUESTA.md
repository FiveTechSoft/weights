# Propuesta MCP (lateral Go self-play, 2026-12-31)

Sin encolar. El MCP valido ambos planes 16/16 por stdio
antes de medir; ninguna friccion nueva. Idea: una
herramienta `selfplay_report` que lea results.json de un
lateral y devuelva veredicto, clausulas y pesos por
generacion en formato uniforme para generar paginas del
libro sin parsear cada INFORME a mano, con puerta de
datos embebidos == results.json como en verify_page.py.

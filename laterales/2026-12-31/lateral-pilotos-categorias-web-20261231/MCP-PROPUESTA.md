# Propuesta MCP (de este lateral)

`validate_plan` funcionó 17/17 a la primera. Propuesta: una
herramienta `check_dynamic_page` que, dada una página HTML del
parche web, verifique sin navegador: núcleo JS presente, 0 recursos
de red externos (salvo enlaces declarados), y que las cifras
selladas impresas en la página coinciden con `results.json`.
Habría cazado al instante cualquier página desincronizada de sus
hechos. Sin encolar; entra si la cadena lo elige.

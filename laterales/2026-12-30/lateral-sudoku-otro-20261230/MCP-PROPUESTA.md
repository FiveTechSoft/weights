# Propuesta MCP desde sudoku-otro (2026-12-30)

Friccion real de uso: la clausula «la deriva duele >= 10»
depende de la fuerza de la deriva elegida, y eso solo se
supo midiendo (diagonal 4x4: 7,1 dirigido, parcial;
forma de caja 6x6: 12,25, positivo). `validate_plan`
podria pedir en planes de deriva/correccion un campo de
fuerza esperada de la deriva: que fraccion del sellado
toca el peldano que deriva y por que deberia doler, para
que una deriva debil se declare antes y no se confunda
con un fallo del proceso. Sin encolar; se aplica si la
cadena lo elige, con tests, al cierre que toque.

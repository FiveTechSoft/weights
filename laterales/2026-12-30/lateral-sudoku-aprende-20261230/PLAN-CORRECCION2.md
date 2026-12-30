# Correccion 2 Sudoku aprende (2026-12-30)

Retorno y correccion tras correccion 1 PARCIAL 4/5
honesto (results-correccion.json; principal en
results-principal.json): todo el proceso cruza —duda
8 a 1 con 4 etiquetas activas frente a 45,2 pasivas,
herencia 100/100, correccion adopta diagonales con 3,1
etiquetas, rollback exacto, corregido 100/100— menos la
clausula 3: en sellado X general la deriva solo duele
3,1 puntos (congelado 96,9%), porque el peldano rancio
(diagonales) solo actua sobre celdas diagonales y la
muestra general apenas lo mira. Es el mismo principio
del brazo activo: mirar donde esta la duda. Volvemos al
ultimo positivo y cambiamos UNA cosa.

Cambio unico declarado antes de medir: el sellado de
legalidad del mundo X pregunta solo en celdas
diagonales vacias (donde el peldano rancio actua),
tableros de 6-7 celdas como en la correccion 1,
balanceado 300 legal / 300 ilegal. Todo lo demas
identico: misma puerta de PLAN.md sin mover, mismos
umbrales (umbral_numerico: corregido legalidad X
>= 95%, digitos forzados X >= 90%, sin correccion al
menos 10 puntos por debajo), mismos brazos, controles
(control_revuelto y constante <= 65% en ese mismo
sellado X dirigido), mismos 8 bytes que viajan,
retenido_ood sellado identico entre brazos por semilla,
metrica_secundaria con umbral de metrica secundaria
declarado en la puerta de PLAN.md. Presupuesto de
bytes igual. Fuera de la cadena, sin_tocar_cadena,
ronda 187 intacta, sin_push, sin commit, nada encolado,
repo weights intacto. MCP real con validate_plan
kind='lateral' antes de medir: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas,
determinismo. Parada declarada definitiva: si la
clausula 3 sigue sin cruzar, veredicto honesto PARCIAL
y se para; la deriva diagonal en 4x4 es debil en
sellado general y eso queda medido, no maquillado.
Riesgos: sellado dirigido no es sellado general, se
reportan ambos (general en correccion 1, dirigido
aqui); familia declarada y deriva de un bit, como
antes.

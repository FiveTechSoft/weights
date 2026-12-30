# Correccion Sudoku aprende (2026-12-30)

Retorno y correccion tras principal PARCIAL 4/5 honesto
(results-principal.json): duda, herencia, coste/rollback
y controles cruzaron; la clausula 3 no, porque con
tableros sellados densos (11-12 celdas puestas) casi toda
ilegalidad ya la caza filas/columnas/cajas y la deriva a
diagonales solo dolia 0,6 puntos (congelado 99,4% frente
a corregido 100%): la sonda sellada apenas miraba el
peldano rancio. Volvemos al ultimo positivo —el proceso
entero funciona— y cambiamos UNA cosa.

Cambio unico declarado antes de medir: el sellado de
legalidad del mundo X usa tableros de 6-7 celdas puestas
en vez de 11-12, para que el conflicto solo-diagonal
sea visible en la muestra balanceada. Todo lo demas
identico: misma puerta de PLAN.md sin mover, mismos
umbrales (umbral_numerico: corregido legalidad X >= 95%,
digitos forzados X >= 90%, sin correccion al menos 10
puntos por debajo), mismos brazos, controles
(control_revuelto y constante <= 65% en ese mismo
sellado X), mismos 8 bytes que viajan, retenido_ood
sellado identico entre brazos por semilla,
metrica_secundaria igual, con umbral de metrica
secundaria declarado en la puerta de PLAN.md. Presupuesto de bytes igual.
Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada encolado, repo weights
intacto. MCP real con validate_plan kind='lateral'
antes de medir: mcp. Checkpoint: results.json
(principal preservado en results-principal.json).
Presupuesto CPU segundos: 10 semillas, determinismo.
Parada declarada: si la clausula 3 sigue sin cruzar,
veredicto honesto PARCIAL y no se sigue ajustando la
sonda. Riesgos: tableros mas ralos tambien mueven el
control_revuelto, se reporta tal cual; la deriva sigue
siendo de un bit y la familia declarada.

# Cierre pieza D falso fallo MCP 2026-12-30

Antonio autorizo el 2026-12-30 21:30 CET ejecutar y probar
el clon scratch de weights. Cierre de la pieza D de
PLAN.md con la misma puerta, sin mover umbrales: retorno
y correccion desde el ultimo positivo (piezas A/B/C
positivas), una cosa, fuera de la cadena,
sin_tocar_cadena, ronda 187 intacta, sin_push, sin
commit, nada_encolado, repo local intacto, sin tocar
roadmap, tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. Todo con MCP real
(engine/wsplang_mcp_server.py) por stdio: validate_plan
kind='lateral' sobre este plan antes de medir, mas
server_info y round_status de solo lectura: mcp.
Checkpoint: results-cierre-d.json y evidencia en
mcp_evidence.json. Presupuesto de bytes a igual coste
declarado entre brazos, bytes que viajan contados
enteros; escala I = (retenido_ood% - control_revuelto%)
/ bytes x 1000 ya declarada en PLAN.md para A/B/C, aqui
metrica_secundaria: crash antes/despues, tests dirigidos,
suite completa, ruff, diff acotado; umbral de metrica
secundaria y umbral_numerico en la puerta. Controles:
control_revuelto y constante ya medidos en A/B/C a igual
coste; en D el control es el clon sin parche (crash) y el
programa NanoWSP que ya imprimia bien (sin regresion).
Semillas declaradas, sellado disjunto, determinismo
repetido, parada declarada: no se ajustan umbrales tras
ver resultados; veredicto honesto. Riesgos declarados:
el parche en scratch no declara 1.0 hasta aplicarse al
cierre 187 trasplantado con suite completa en main.

## Puerta (misma de PLAN.md clausula 1, no se mueve)

POSITIVO de la pieza D si todo, umbral_numerico en cada
clausula:
1. MCP validate_plan valido antes de medir, evidencia
   guardada.
2. En clon scratch de main: crash reproducido antes del
   parche ejecutando de verdad el programa NanoWSP2
   imprint_batch (run_program ok=false tras escribir el
   modelo, o TypeError None:.2f en CLI), ausente despues
   del parche (ok=true, condition_number numerico).
3. Tests dirigidos verdes y ruff limpio en el clon,
   suite completa verde (deseleccionados solo declarados
   por historia/modelos ausentes en clon, si los hay),
   diff solo en los dos ficheros engine/wsplang_ops.py
   y engine/wsplang.py.
4. Determinismo repetido 2/2 y veredicto honesto con
   limites. Umbrales numericos: crash antes 1/1,
   crash despues 0/2 repeticiones, tests dirigidos
   >= 1 verde y 0 fallos, suite 0 fallos, ruff 0
   errores, diff <= 2 ficheros.

Si cruza, la pieza entera pasa de PARCIAL a POSITIVO
(A/B/C ya positivos). Si no cruza, retorno y correccion
con puerta nueva declarada antes, sin mover esta.
Siguiente sin encolar: aplicar al cierre 187.

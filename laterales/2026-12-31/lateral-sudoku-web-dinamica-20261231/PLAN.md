# Lateral Sudoku dinamico en web, paso a paso (2026-12-31)

Antonio el 2026-12-31 05:57 CET: «Puede resolver sudokus de
forma dinamica y ver como los resuelve paso a paso desde
nuestra web ?» Esta pieza prepara la pagina dinamica del
libro web (parche, sin aplicar: espera cierre de la 187
como el parche web-libro) donde el sudoku se resuelve en
el navegador paso a paso: cada paso muestra la celda, el
digito deducido y el por que (eliminacion por pares
fila/columna/caja, la regla heredada de 8 bytes de
lateral-sudoku-grande-20261230 e interrogada en
lateral-sudoku-interroga-20261230), con controles
reproducir/pausar/paso a paso/reiniciar y velocidad.
Escala comun: **I = (retenido_ood% - control_revuelto%) /
bytes que viajan x 1000**. metrica_secundaria: puzles
sellados resueltos exactos, pasos con por que verificado,
tiempo; umbral de metrica secundaria declarado en la
puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas
server_info y round_status de solo lectura: mcp.
Checkpoint: results.json. Presupuesto CPU segundos: 20
puzles sellados 9x9 de solucion unica verificada, semillas
nuevas no usadas antes, determinismo repetido. Parada
declarada: no se ajustan semillas, puzles ni umbrales tras
ver resultados; veredicto honesto. Retorno y correccion:
si una clausula no cruza, volver al ultimo positivo,
cambiar una cosa con puerta nueva declarada antes en
PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Que se construye (declarado antes)

Pagina estatica autocontenida `parche/docs/libro/
sudoku-dinamico.html` (sin backend, sin red): tablero 9x9,
motor de deduccion en JavaScript puro espejo del nucleo
verificado (candidatos por pares; paso = celda con un
solo candidato, con citas del por que; si ninguna, busqueda
MRV declarada como arnes, igual que en Python), traza de
pasos reproducible, y puzles sellados incrustados generados
con semillas nuevas. El nucleo JS se extrae a
`parche/docs/libro/sudoku-core.js` para poder verificarlo
fuera del navegador con node sobre los mismos puzles
sellados: lo que se ve en la web es lo que se mide.

## Sellado y controles (declarados antes)

20 puzles 9x9 nuevos, solucion unica verificada por
oraculo independiente en Python (conteo de soluciones con
tope 2), 30-36 pistas, semillas nuevas. Presupuesto de
bytes a igual coste: brazos con los mismos 8 bytes que
viajan declarados, bytes contados en cada brazo:

1. Dinamico: nucleo JS de la pagina, traza paso a paso.
2. control_revuelto: mismo nucleo con geometria de pares
   permutada (semilla declarada), mismos puzles.
3. constante: rellena siempre el digito 1 en celdas vacias.

controles todos declarados. Oraculo Python verifica:
solucion final exacta y pistas respetadas, cada paso con
por que cita pares reales que descartan los otros 8
digitos (pasos MRV marcados como busqueda, sin por que de
eliminacion), y determinismo identico en dos corridas.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula:
1. Sellado: >= 19/20 puzles exactos con el nucleo JS.
2. Por que verificado en >= 95% de los pasos de deduccion
   (citas pares reales, 8 descartados cubiertos).
3. Controles: control_revuelto <= 2/20 exactos, constante
   0/20, I y determinismo identico declarados.
4. Pagina: autocontenida (0 peticiones de red en el HTML),
   controles reproducir/pausa/paso/reinicio presentes, y
   la traza que pinta es la del nucleo verificado (mismo
   fichero sudoku-core.js, hash declarado en results.json).

PARCIAL si cruzan 1 y 3 pero falla 2 o 4. NEGATIVO en otro
caso. Veredicto honesto (veredicto). Riesgos: la deduccion
vive en la regla de pares (8 bytes) y la busqueda MRV es
arnes declarado, no pesos; la pagina es parche sin
aplicar hasta el cierre de la 187 y la web publica aun no
la presenta; puzles generados por nosotros, no de un
humano. Siguiente pieza sin encolar: aplicar el parche al
cierre de la 187 junto al web-libro y verificar en la web
publica.

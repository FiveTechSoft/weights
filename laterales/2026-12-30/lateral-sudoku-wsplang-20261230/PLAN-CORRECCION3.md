# Correccion 3 Sudoku WSP-Lang (2026-12-30)

Correccion 2 PARCIAL honesto: NanoWSP con codificacion de
conjunto, run_program ok, digito que falta sellado
retenido_ood 99%, pero 20 sudokus 11/20 exactos
(consultas en forzadas 815/825: a 99% por consulta, un
sudoku con decenas de forzadas casi siempre tropieza),
controles control_revuelto 0%, base 1%, constante 10%,
abstencion 100%, determinismo identico.

Retorno y una sola cosa cambiada: eta del imprint_batch
de 5.0 a 15.0, mas margen a la escritura en pesos. Todo
lo demas igual: mismo NanoWSP, misma codificacion,
mismos 900 pares, mismas 100 preguntas selladas
disjuntas, mismos 20 sudokus, mismos brazos y controles,
presupuesto de bytes a igual coste (bytes que viajan
declarados por brazo), metrica_secundaria igual, umbral
de metrica secundaria declarado en la puerta, checkpoint
results-correccion3.json, mcp con validate_plan
kind='lateral' antes de medir y check_program,
compile_program y run_program reales por stdio. Fuera de
la cadena, sin_tocar_cadena, ronda 187 intacta, sin_push,
sin commit, nada encolado a la cadena; la cadena elige,
repo intacto. Parada declarada y veredicto honesto como
en PLAN.md. Riesgos: eta mayor puede distorsionar o
chocar con el write guard max_delta_norm=100; geometria
de pares y busqueda MRV en el arnes declarado;
abstencion de la envoltura por tipo.

## Puerta de la correccion 3 (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula:
1. MCP: validate_plan valido antes de medir y
   check_program, compile_program y run_program con ok
   en el brazo portado, evidencia guardada.
2. Digito que falta sellado retenido_ood >= 95%, solape
   de prompts con imprint = 0.
3. Veinte sudokus: 20/20 exactos, sin sustitucion.
4. Abstencion fuera del mundo = 100% (envoltura).
5. Controles: control_revuelto <= 30%, base <= 30%,
   constante <= 20%, I y determinismo identico
   declarados.

PARCIAL si cruza la clausula 1 y al menos una de 2-3 con
controles en su sitio. NEGATIVO en otro caso; si no
cruza, el veredicto de la pieza queda PARCIAL de las
correcciones 1-2, sin maquillar. Veredicto honesto
(veredicto).

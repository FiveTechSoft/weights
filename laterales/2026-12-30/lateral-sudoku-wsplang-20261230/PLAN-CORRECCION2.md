# Correccion 2 Sudoku WSP-Lang (2026-12-30)

Correccion 1 PARCIAL honesto: codificacion de conjunto,
digito que falta sellado retenido_ood 100%, 20 sudokus
20/20 exactos con 1126/1126 consultas en forzadas,
controles control_revuelto 0%, base 0%, constante 10%,
abstencion 100%, determinismo identico; solo fallo
run_program ok=false por el bug de impresion del motor
(condition_number None con NanoWSP2), con pasos ok y
modelo escrito.

Retorno y una sola cosa cambiada: la arquitectura del
programa, NanoWSP (2 capas, d=64, d_ff=128, vocab=100,
imprint en capa 1) en vez de NanoWSP2, cuyo
imprint_batch si devuelve condition_number. Todo lo demas
igual: misma codificacion de conjunto, mismos 900 pares,
mismas 100 preguntas selladas disjuntas, mismos 20
sudokus, mismos brazos y controles, presupuesto de bytes
a igual coste (bytes que viajan declarados por brazo),
metrica_secundaria igual, umbral de metrica secundaria
declarado en la puerta, checkpoint
results-correccion2.json, mcp con validate_plan
kind='lateral' antes de medir y check_program,
compile_program y run_program reales por stdio. Fuera de
la cadena, sin_tocar_cadena, ronda 187 intacta, sin_push,
sin commit, nada encolado a la cadena; la cadena elige,
repo intacto. Parada declarada y veredicto honesto como
en PLAN.md. Riesgos: capacidad de imprint menor
(d_ff=128 frente a 256) puede bajar el sellado; la
geometria de pares y la busqueda MRV siguen en el arnes
declarado; abstencion de la envoltura por tipo.

## Puerta de la correccion 2 (declarada antes, no se mueve)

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
controles en su sitio. NEGATIVO en otro caso; si esta
correccion no cruza, el veredicto de la pieza queda el
PARCIAL de la correccion 1, sin maquillar. Veredicto
honesto (veredicto).

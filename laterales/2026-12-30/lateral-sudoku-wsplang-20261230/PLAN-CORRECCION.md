# Correccion Sudoku WSP-Lang (2026-12-30)

Principal NEGATIVO honesto: codificacion cruda
fila+columna+caja, digito que falta sellado retenido_ood
78,0% (puerta 95%), 20 sudokus 0/20 exactos (consultas al
modelo en forzadas 134/159), controles
control_revuelto 0%, base sin imprint 0%, constante 10%,
abstencion 100%, determinismo identico. Ademas
run_program devolvio ok=false con los 2 pasos en ok y el
modelo escrito: bug de impresion del motor, el handler de
imprint_batch espera condition_number y NanoWSP2 devuelve
unreg_condition/reg_condition, y wsplang.py formatea None
con :.2f. No se maquilla: la clausula MCP del principal
no cruzo.

Retorno al ultimo positivo (interrogado Python) y una
sola cosa cambiada: la codificacion. Prompt nuevo =
digitos presentes en los pares de la celda, en orden
barajado, + '=' (9 chars); el modelo debe deducir el
complemento sin importar el orden, que es la ley de
eliminacion sin la geometria cruda. Todo lo demas igual:
mismo NanoWSP2, mismo imprint_batch via MCP, 900 pares
(100 permutaciones por digito respuesta, semillas nuevas
declaradas en el generador), mismas 100 preguntas
selladas (prompts de conjunto disjuntos de los de
imprint, solape 0 comprobado), mismos 20 sudokus, mismos
brazos y controles, presupuesto de bytes a igual coste
(bytes que viajan = .wspl + pares, declarados por brazo),
metrica_secundaria igual, umbral de metrica secundaria declarado en la puerta, checkpoint
results-correccion.json, mcp con validate_plan
kind='lateral' antes de medir y check_program,
compile_program y run_program reales por stdio.
Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada encolado a la cadena; la cadena elige, repo intacto.
Parada declarada y veredicto honesto como en PLAN.md.
Riesgos: la geometria de pares la extrae el arnes (en el
principal tambien la leia el modelo del contexto crudo;
aqui se declara que el arnes entrega el conjunto), la
busqueda MRV sigue en el arnes porque WSP-Lang no tiene
op de busqueda, y el bug de impresion puede repetir
run_program ok=false con pasos ok.

## Puerta de la correccion (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula:
1. MCP: validate_plan valido antes de medir,
   check_program y compile_program ok, y run_program con
   los pasos en ok y modelo escrito; si run_program
   devuelve ok=false solo por el bug de impresion
   documentado, se declara y la pieza no pasa de PARCIAL
   por esa clausula.
2. Digito que falta sellado retenido_ood >= 95%, solape
   de prompts con imprint = 0.
3. Veinte sudokus: 20/20 exactos, sin sustitucion.
4. Abstencion fuera del mundo = 100% (envoltura).
5. Controles: control_revuelto <= 30%, base <= 30%,
   constante <= 20%, I y determinismo identico
   declarados.

PARCIAL si cruzan 2-5 y solo falla la parte run_program
de la clausula 1 por el bug documentado. NEGATIVO en
otro caso. Veredicto honesto (veredicto).

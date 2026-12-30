# Lateral Sudoku portado a WSP-Lang (2026-12-30)

Antonio el 2026-12-30 18:49 CET: «Puedes portarlo a wsplang?
Usaste el mcp? Como?» tras pedir el codigo en wsplang para
crear el LLM de sudokus y decirle que no habia programa
.wspl, solo experimento Python preservado
(lateral-sudoku-interroga-20261230, POSITIVO 6/6; y
lateral-sudoku20 / lateral-sudoku-grande, 20/20 por mundo).
Esta pieza porta la deduccion «que digito falta» a un
programa .wspl real: init_architecture crea un NanoWSP2 en
scratch e imprint_batch escribe en sus pesos, en forma
cerrada sin gradientes, las asociaciones contexto->digito
que faltaba. El modelo resultante se interroga generando
1 token por pregunta sellada. Escala comun:
**I = (retenido_ood% - control_revuelto%) / bytes que
viajan x 1000**, con bytes que viajan = bytes del .wspl +
bytes del fichero de pares que el programa consume, a
igual coste entre brazos (presupuesto de bytes a igual
coste declarado: todos los brazos declaran los mismos
bytes que viajan). metrica_secundaria: acierto sellado por
brazo, 20 sudokus exactos, abstencion, tiempo CPU;
umbral de metrica secundaria declarado en la puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto
(el programa y los modelos viven en scratch, rutas
absolutas; ningun paso escribe en el repo), sin tocar
roadmap, tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio antes de
medir y para el trabajo real, no solo para validar:
validate_plan kind='lateral' sobre este plan antes de
medir, y despues check_program, compile_program y
run_program sobre el .wspl de cada brazo, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json y la evidencia MCP en mcp_evidence.json.
Presupuesto CPU segundos: 100 preguntas selladas de digito
que falta, 20 sudokus 9x9 sellados de solucion unica,
semillas nuevas no usadas en pares ni en piezas
anteriores, determinismo repetido de la generacion.
Parada declarada: no se ajustan semillas, codificacion,
brazos ni umbrales tras ver resultados; veredicto
honesto. Retorno y correccion: si una clausula no cruza,
volver al ultimo positivo (el interrogado Python), cambiar
una cosa con puerta nueva declarada antes en
PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Codificacion principal (declarada antes)

Contexto crudo: prompt = fila (9 chars, '?' en la celda
preguntada, '.' vacio) + columna (9, '?' en su fila) +
caja 3x3 (9, '?' en su posicion) + '='; 28 chars.
Pares de imprint: tableros ralos generados de soluciones
validas permutadas donde los pares de la celda contienen
los otros 8 digitos (respuesta unica deducible por
eliminacion, como en el interrogado Python); 900 pares,
100 por digito respuesta, semillas de imprint declaradas
en el generador. Ningun prompt sellado coincide con un
prompt de imprint (se comprueba y se declara el solape:
debe ser 0). El .wspl declara presupuestos
allow_write=true, max_delta_norm=100 como
create_nanowsp2_batch, y escribe solo en scratch.

## Preguntas selladas y 20 sudokus (declarados antes)

1. Digito que falta: 100 tableros ralos sellados, semillas
   nuevas, misma construccion que el tipo 1 del
   interrogado Python. El modelo genera 1 token; acierto
   si es el digito deducido. Oraculo independiente.
2. Veinte sudokus 9x9 sellados de solucion unica
   verificada, 32 pistas. Resolucion asistida declarada:
   el arnes Python hace la busqueda MRV y la geometria de
   pares (WSP-Lang no tiene op de busqueda ni bucles: ese
   limite es parte del resultado), y en cada celda forzada
   (un solo candidato) pregunta al modelo con la
   codificacion del brazo; si el modelo responde otro
   digito, ese sudoku cuenta fallado, sin sustitucion ni
   respaldo del arnes. Exacto = tablero final igual a la
   solucion unica.
3. Abstencion fuera del mundo: 50 preguntas de tipos no
   declarados (capital, ajedrez, digito 10, celda fuera,
   suma). La abstencion la hace la envoltura por tipo
   declarado, igual que en el interrogado Python (alli
   tambien era por tipo, no comprension de la frase); se
   declara asi y no se atribuye al modelo.

## Brazos y controles

1. Portado: .wspl con imprint_batch de los 900 pares.
2. control_revuelto: mismo .wspl y mismos bytes que
   viajan, pares con el digito respuesta permutado por una
   permutacion fija declarada (geometria de la respuesta
   revuelta); mismas preguntas selladas.
3. Base sin imprint: mismo init_architecture, sin paso
   imprint_batch (control de que la respuesta sale de lo
   escrito en pesos, no de la arquitectura).
4. constante: siempre digito 1. controles todos
   declarados.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula:
1. MCP: validate_plan valido antes de medir y
   check_program, compile_program y run_program con ok
   en el brazo portado, evidencia guardada.
2. Digito que falta sellado retenido_ood >= 95% en el
   portado, solape de prompts con imprint = 0.
3. Veinte sudokus: 20/20 exactos con el modelo en las
   celdas forzadas, sin sustitucion del arnes.
4. Abstencion fuera del mundo = 100% (envoltura por tipo
   declarado).
5. Controles: control_revuelto <= 30% y base sin imprint
   <= 30% y constante <= 20% en digito que falta, a igual
   coste de bytes que viajan; I y determinismo identico
   declarados.

PARCIAL si cruzan 1 y 4 y al menos una de 2-3 con
controles en su sitio. NEGATIVO en otro caso. Veredicto
honesto (veredicto). Riesgos: WSP-Lang programa pesos, no
es computo general: no hay op sudoku ni busqueda, asi que
el solver completo no vive en el .wspl, vive la deduccion
escrita en pesos mas un arnes de busqueda declarado; la
codificacion cruda puede no generalizar desde 900 pares
con capacidad de imprint limitada (d_ff=256); la
abstencion es de la envoltura. Si la codificacion cruda
falla, retorno y correccion con una sola cosa cambiada y
puerta nueva declarada antes. Siguiente pieza sin
encolar: op de busqueda en el lenguaje o codificacion
canonica del conjunto de pares, solo si Antonio la lanza.

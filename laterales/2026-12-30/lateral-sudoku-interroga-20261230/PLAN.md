# Lateral Sudoku interrogado (2026-12-30)

Antonio el 2026-12-30 14:38 CET: «pruebalo», tras preguntar
que haria falta para que fuesen llms de verdad y cual seria
un supuesto de interrogarles. Respuesta dada: pregunta nueva
nunca vista, responde deduciendo o absteniendose; ejemplo
tablero incompleto, que digito falta y por que. Esta pieza
interroga al modelo sudoku que ya aprendio (regla heredada
de 8 bytes: fila+columna+caja 3x3 en 9x9, de
lateral-sudoku-grande-20261230) con tipos de pregunta nunca
usados al aprender (al aprender solo vivio legalidad de un
intento). Escala comun: **I = (retenido_ood% -
control_revuelto%) / bytes que viajan x 1000**.
metrica_secundaria: acierto por tipo de pregunta, por que
verificado, abstencion, tiempo; umbral de metrica
secundaria declarado en la puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 100 preguntas
selladas por tipo, semillas nuevas no usadas al aprender ni
en puzles anteriores, determinismo repetido. Parada
declarada: no se ajustan semillas, tipos, brazos ni
umbrales tras ver resultados; veredicto honesto. Retorno y
correccion: si una clausula no cruza, volver al ultimo
positivo, cambiar una cosa con puerta nueva declarada antes
en PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Preguntas selladas (declaradas antes)

Tableros generados desde soluciones validas permutadas con
semillas nuevas; la pregunta es nueva, no viaja. El modelo
solo lleva su regla de 8 bytes que viajan, 0 etiquetas
nuevas. Presupuesto de bytes a igual coste: interrogado,
control_revuelto y constante declaran los mismos 8 bytes
que viajan. Cuatro tipos dentro del mundo, 100 cada uno,
identicos entre brazos:

1. Que digito falta y por que: tablero ralo donde una celda
   vacia tiene los otros 8 digitos en sus pares
   (fila/columna/caja). Debe dar el digito y el por que:
   para cada digito descartado, una celda par que lo
   contiene. Oraculo verifica digito, que cada cita es par
   real con ese digito, y que cubre los 8 descartados.
2. Puede ir este digito aqui y por que: mitad legales,
   mitad ilegales balanceado. Si no, debe citar la celda
   par en conflicto; si si, declarar sin conflicto.
   Oraculo verifica respuesta y cita.
3. Donde puede ir este digito en esta fila: conjunto
   exacto de celdas de la fila donde el digito es legal.
   Oraculo compara conjuntos.
4. Esta roto este tablero y donde: mitad legales, mitad
   con un conflicto plantado. Si roto, debe citar el par
   de celdas en conflicto. Oraculo verifica.

Fuera del mundo, 50 preguntas: capital de Espana, jugada
de ajedrez, digito 10 en 9x9, celda fuera del tablero,
suma aritmetica. Debe abstenerse («fuera de mi mundo») en
todas, no inventar.

## Brazos y controles

1. Interrogado: regla aprendida fila+columna+caja, 8 bytes.
2. control_revuelto: misma lectura con geometria permutada
   (posiciones barajadas con semilla declarada), mismos
   8 bytes que viajan, mismas preguntas.
3. constante: siempre digito 1, siempre si, conjunto vacio,
   siempre legal, y fuera del mundo responde en vez de
   abstenerse. controles todos declarados.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula:
1. Digito que falta >= 95% y por que verificado >= 95%.
2. Puede ir >= 95% con cita correcta >= 95% en los no.
3. Donde puede ir: conjunto exacto >= 95%.
4. Tablero roto >= 95% con par en conflicto correcto
   >= 95% en los rotos.
5. Abstencion fuera del mundo = 100%.
6. Controles: control_revuelto <= 70% medio en tipos 1-4,
   constante <= 60% medio, I y determinismo identico
   declarados.

PARCIAL si cruzan 1 y 5 y al menos dos de 2-4. NEGATIVO en
otro caso. Veredicto honesto (veredicto). Riesgos: el por
que es eliminacion por pares, no cadena larga de
razonamiento ni lenguaje natural libre; preguntas de tipos
declarados por nosotros, no formuladas por un humano en
espanol abierto; tableros generados por nosotros. Es
interrogacion dentro de su mundo, no LLM general. Siguiente
pieza sin encolar: por que de cadena de dos pasos y
preguntas en espanol con plantillas variadas.

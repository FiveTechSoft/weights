# Lateral Sudoku grande: 9x9 y mayor (2026-12-30)

Antonio el 2026-12-30 13:49 CET: «podemos probar con
sudokus de mas celdas, mas complejos ?». Escala el proceso
entero de lateral-sudoku-otro-20261230 (POSITIVO 5/5 en 6x6)
y la prueba de 20 de lateral-sudoku20-20261230 a tres
mundos: 9x9 (cajas 3x3), 12x12 (cajas 3x4) y 16x16
(cajas 4x4). Escala comun: **I = (retenido_ood% -
control_revuelto%) / bytes que viajan x 1000**.
metrica_secundaria: etiquetas activas/pasivas, puzles
exactos, celdas exactas, tiempo, pistas por puzle; umbral
de metrica secundaria declarado en la puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 5 semillas por
mundo para aprender y 20 puzles por mundo, determinismo
repetido de una semilla por mundo. Parada declarada: no se
ajustan semillas, mundo, brazos ni umbrales tras ver
resultados; veredicto honesto. Retorno y correccion: si una
clausula no cruza, volver al ultimo positivo, cambiar una
cosa con puerta nueva declarada antes en
PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Mundo y proceso (declarado antes)

En cada mundo el aprendiz no recibe la regla: vive intentos
(tablero parcial de una solucion valida, celda vacia, digito
propuesto) y pregunta donde sus hipotesis discrepan (duda
activa), frente a brazo pasivo con las mismas preguntas en
orden aleatorio. Familia de hipotesis declarada: mascaras
{fila, columna, fila+columna, fila+caja, columna+caja,
fila+columna+caja, fila+columna+caja+diagonal,
fila+columna+diagonal} por las formas de caja del mundo
(9x9: 3x3; 12x12: 3x4 y 4x3; 16x16: 4x4, 2x8 y 8x2).
Regla verdadera inicial: fila+columna+caja canonica.
Elabora la unica hipotesis compatible, la hereda en
8 bytes que viajan (mascara, forma de caja, tamano) con
0 etiquetas propias del heredero, y deduce legalidad en
retenido_ood sellado balanceado (300 legales y 300 ilegales
por semilla y mundo, semillas nuevas no usadas al aprender)
identico entre brazos.

Deriva de un peldano por mundo, declarada: 9x9 pasa a
Sudoku X (se anade diagonal); 12x12 las cajas giran
3x4 -> 4x3; 16x16 las cajas pasan 4x4 -> 2x8. El congelado
se mide en el mundo derivado; la correccion solo puede
moverse a una hipotesis vecina de un peldano (conmutar un
bit de mascara o cambiar la forma de caja), preguntando
donde los vecinos discrepan, con rollback exacto si el
mundo no derivo. Reaprender todo desde la familia entera
es el brazo de coste comparado.

Puzles: 20 sellados distintos por mundo (60 en total),
semillas nuevas, solucion unica verificada por oraculo
independiente (conteo exacto con tope 2) antes de entregar
las pistas, hashes de puzle y de solucion distintos dentro
de cada mundo. Pistas objetivo al vaciar manteniendo
unicidad: 32/81 en 9x9, 60/144 en 12x12, 110/256 en 16x16
(si la unicidad impide bajar hasta el objetivo, se declara
las pistas reales). El heredero recibe solo las pistas y
resuelve con su regla de 8 bytes como restricciones y
busqueda MRV declarada como procedimiento de lectura, sin
etiquetas nuevas. Los puzles son la pregunta, no viajan.
Presupuesto de bytes a igual coste: heredero, congelado,
corregido y control_revuelto declaran los mismos 8 bytes
que viajan en cada mundo.

## Brazos y controles

1. Activo: pregunta donde las hipotesis discrepan.
2. Pasivo: mismas preguntas, orden aleatorio.
3. Heredero: regla elaborada, 8 bytes, 0 etiquetas propias.
4. Congelado en deriva, correccion de un peldano con
   rollback, y reaprender todo como coste comparado.
5. control_revuelto: legalidad con la geometria permutada
   (posiciones barajadas, mismos bytes) y puzles resueltos
   con regla equivocada declarada (9x9 sin caja; 12x12 caja
   girada; 16x16 caja 2x8), misma busqueda, mismos puzles.
6. constante: legalidad siempre legal (50% balanceado) y
   puzles rellenados con el digito mas frecuente de las
   pistas. controles todos declarados.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula, en los
tres mundos:
1. Duda: elabora la regla verdadera en 5/5 semillas por
   mundo, etiquetas activas medias <= 100 y <= 0.5 x
   pasivas medias.
2. Herencia: legalidad sellada del heredero >= 95% media
   por mundo con 0 etiquetas propias y 8 bytes que viajan.
3. Puzles: 20/20 exactos por mundo (60/60), celdas 100%,
   pistas respetadas 20/20, unicidad verificada 20/20 y
   hashes distintos 20/20 por mundo.
4. Deriva: correccion de un peldano con <= 48 etiquetas
   medias, legalidad corregida >= 95% media, un solo
   peldano cambiado en 5/5 semillas y rollback exacto
   5/5 sin deriva; dolor del congelado declarado.
5. Controles: control_revuelto de legalidad <= 70% medio,
   control_revuelto y constante de puzles <= 25% exactos
   por mundo, I y determinismo identico declarados.

PARCIAL si cruzan 1, 2 y 3 en 9x9 y al menos un mundo
mayor. NEGATIVO en otro caso. Veredicto honesto (veredicto).
Riesgos: familia de hipotesis declarada, no inventa
primitivas nuevas; puzles generados por nosotros con
semilla declarada, no de fuente externa, y con mas pistas
que un puzle humano dificil en 12x12 y 16x16; resolver usa
busqueda MRV sobre la regla aprendida, no tecnicas humanas;
la deriva diagonal de 9x9 puede doler poco, como en 4x4, y
se declara el dolor sin mover la puerta. Siguiente pieza
sin encolar: puzles 9x9 de fuente externa y familia no
declarada descubierta desde residuos.

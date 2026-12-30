# Lateral Sudoku 20: resolver 20 sudokus distintos (2026-12-30)

Antonio el 2026-12-30 13:47 CET: «ponlo a prueba que
resuelva 20 sudokus distintos». Prueba del modelo de
lateral-sudoku-otro-20261230 (POSITIVO 5/5): heredero de
8 bytes que viajan con la regla elaborada viviendo
(filas+columnas+cajas 2x3 en 6x6), 0 etiquetas propias
en esta prueba. Escala comun: **I = (retenido_ood% -
control_revuelto%) / bytes que viajan x 1000**.
metrica_secundaria: celdas exactas por puzle, tiempo por
puzle, pistas por puzle; umbral de metrica secundaria
declarado en la puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 20 puzles,
determinismo repetido completo. Parada declarada: no
se ajustan semillas, mundo, brazos ni umbrales tras ver
resultados; veredicto honesto. Retorno y correccion: si
una clausula no cruza, volver al ultimo positivo, cambiar
una cosa con puerta nueva declarada antes en
PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Mundo y proceso (declarado antes)

Sudoku 6x6, digitos 1-6, el mundo del modelo probado.
20 puzles sellados distintos, generados con semillas
nuevas 2026123001..2026123020 no usadas en el lateral
anterior, cada uno con solucion unica verificada por
oraculo independiente (conteo exacto de soluciones con
tope 2) antes de entregar el puzle al modelo. Distintos:
20 rejillas de pistas distintas y 20 soluciones distintas,
comprobado por hash. retenido_ood sellado e identico
entre brazos: los mismos 20 puzles para modelo y controles.
El modelo recibe solo las pistas, nunca la solucion.
Resuelve aplicando su regla heredada de 8 bytes
(filas+columnas+cajas 2x3) como restricciones y busqueda
con retroceso eligiendo la celda con menos candidatos
(MRV), declarado: la regla es lo aprendido, la busqueda
es el procedimiento de lectura, no aprende nada nuevo ni
recibe etiquetas. Presupuesto de bytes: artefacto,
heredero y revuelto declaran los mismos 8 bytes que
viajan; los puzles son la pregunta, no viajan en el modelo.

## Brazos y controles

1. Modelo heredero: regla 8 bytes, 0 etiquetas propias.
2. control_revuelto: mismos 8 bytes con la geometria de
cajas permutada (cajas 3x2 en vez de 2x3, el peldaño
revuelto de la deriva), misma busqueda, mismos puzles.
3. constante: rellena huecos con el digito mas frecuente
de las pistas, sin regla. controles todos declarados.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula:
1. Resolucion exacta: 20/20 puzles con la rejilla
   completa identica a la solucion unica sellada
   (retenido_ood = 100% de puzles, 100% de celdas).
2. Pistas respetadas: 20/20 salidas conservan todas las
   pistas dadas, sin cambiar ninguna.
3. Unicidad y distincion: 20/20 puzles con solucion
   unica verificada por oraculo y 20 hashes de puzle y
   20 de solucion distintos.
4. Controles: control_revuelto y constante resuelven
   <= 25% de puzles exactos (<= 5/20).
5. I, bytes que viajan (8), tiempo total y por puzle y
   determinismo identico en repeticion completa
   declarados.

PARCIAL si resuelve >= 18/20 exactos cruzando 2 y 3.
NEGATIVO en otro caso. Veredicto honesto (veredicto).
Riesgos: 6x6, no 9x9 —el modelo probado es de ese mundo
y no se le pide otro—; la familia de hipotesis fue
declarada al aprender, limite ya declarado; resolver usa
busqueda MRV sobre la regla aprendida, no tecnicas
humanas ni aprendizaje nuevo; puzles generados por
nosotros con semilla declarada, no de un libro externo.
Siguiente pieza sin encolar: 20 sudokus 9x9 tras aprender
ese mundo con el mismo proceso, y puzles de fuente externa.

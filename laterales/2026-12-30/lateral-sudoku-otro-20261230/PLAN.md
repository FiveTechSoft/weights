# Lateral Sudoku otro camino: deriva fuerte en mundo mayor (2026-12-30)

Antonio el 2026-12-30 13:34 CET: «reintenta otro camino
con sudokus». Retorno y correccion desde el parcial
anterior (lateral-sudoku-aprende-20261230, PARCIAL 4/5):
el proceso entero funciono (duda, elaboracion, herencia,
correccion de un peldano, rollback) pero la deriva
diagonal en 4x4 dolia solo 7,1 puntos dirigidos, bajo la
puerta de 10. Otro camino, una sola cosa cambiada: mundo
mayor 6x6 y deriva fuerte —las cajas cambian de forma,
de 2x3 a 3x2— manteniendo proceso, puerta y umbrales.
Escala comun: **I = (retenido_ood% -
control_revuelto%) / bytes que viajan x 1000**.
metrica_secundaria: etiquetas de vida activa frente a
pasiva, etiquetas de correccion, digitos forzados y
curva de duda; umbral de metrica secundaria declarado
en la puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas,
determinismo repetido en semilla 0. Parada declarada: no
se ajustan semillas, mundo, brazos ni umbrales tras ver
resultados; veredicto honesto. Retorno y correccion: si
una clausula no cruza, volver al ultimo positivo, cambiar
una cosa con puerta nueva declarada antes en
PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Mundo y proceso (declarado antes)

Sudoku 6x6, digitos 1-6. Ley inicial del mundo: filas,
columnas y cajas 2 filas x 3 columnas. El aprendiz NO
conoce la ley: vive intentos (tablero parcial de una
solucion valida, celda vacia, digito) y el mundo responde
solo legal/ilegal. Sin trampas: no ve la solucion
completa ni las unidades; solo anota intentos vividos y
su respuesta.

Familia de hipotesis declarada (forma dada, limite
declarado como antes): 12 reglas —8 conjuntos de unidades
(solo filas; solo columnas; filas+columnas; filas+cajas;
columnas+cajas; filas+columnas+cajas;
filas+columnas+cajas+diagonales; filas+columnas+
diagonales) con las reglas con cajas en dos formas de
caja, 2x3 y 3x2—. Cada hipotesis predice legal si el
digito no choca en sus unidades con lo ya puesto.

1. **Vivir anotando duda.** Pool de 4000 intentos
candidatos por semilla (tableros de 18-26 celdas puestas).
La duda anotada es el numero de hipotesis vivas (errores
0 en lo vivido) tras cada etiqueta. Brazo activo: pregunta
el intento donde las vivas mas discrepan (maximiza el
minimo entre predicciones legal e ilegal; empate, el
primero del pool). Brazo pasivo: mismo pool en orden
aleatorio. Ambos paran al quedar una viva; se cuentan
etiquetas hasta duda 1.
2. **Elaborar la regla.** La hipotesis viva unica es la
regla elaborada; se anota si es la verdadera y con
cuantas etiquetas y que curva de duda.
3. **Heredar.** El heredero recibe solo el artefacto de
8 bytes que viajan (lado, alto caja, ancho caja, mascara
de unidades, digitos, version, duda final, log2 de
etiquetas de vida), sin ningun intento vivido, 0
etiquetas propias. Responde sellado nuevo de semillas
distintas: legalidad balanceada (300 legal / 300 ilegal
por semilla) y digitos forzados en 30 puzles por semilla
con solucion unica verificada por el oraculo.
retenido_ood sellado e identico entre brazos por semilla.
4. **Corregir el peldano rancio, deriva fuerte.** La ley
deriva: las cajas pasan de 2x3 a 3x2, lo demas igual.
El heredero congelado (sin correccion) se mide en
sellado derivado. Correccion de un solo peldano:
candidatas = regla heredada y sus vecinas de un cambio
(apagar filas, apagar columnas, apagar cajas, encender
diagonales, cambiar la forma de caja a 3x2); preguntas
activas donde las candidatas vivas discrepan, maximo 48
etiquetas, hasta una viva; se adopta solo si la viva
unica difiere, si la viva es la heredada hay rollback
(no se toca nada). Solo puede cambiar un peldano.
Control de rollback: la misma correccion ofrecida en el
mundo viejo sin deriva debe no cambiar la regla.
Brazo reaprender todo: vida activa desde cero en mundo
derivado con la familia entera, etiquetas contadas, solo
como coste de comparacion.
5. **Controles.** control_revuelto: mismos 8 bytes con
la geometria de celdas permutada al azar por semilla,
medido en sellado derivado corregido; constante: clase
mayoritaria (legalidad balanceada, 50% esperado); sin
correccion y pasivo arriba. controles todos declarados.
Presupuesto de bytes: artefacto, heredero y revuelto
declaran los mismos 8 bytes que viajan; la vida y las
etiquetas se cuentan aparte, no viajan.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas, umbral_numerico
en cada clausula:
1. Duda: hipotesis vivas iniciales > 1 y finales = 1 con
   la regla verdadera en 10/10 semillas; etiquetas
   activas medias <= 100 y <= 50% de las pasivas.
2. Herencia: heredero con 0 etiquetas propias,
   retenido_ood legalidad mundo viejo >= 95% y digitos
   forzados >= 95%.
3. Deriva fuerte y correccion: corregido en sellado
   derivado legalidad >= 95% y digitos forzados >= 90%;
   sin correccion al menos 10 puntos por debajo del
   corregido en legalidad derivada (la deriva duele de
   verdad, la clausula que no cruzo en 4x4).
4. Coste y rollback: etiquetas de correccion medias
   <= 48, solo un peldano cambiado en 10/10, rollback en
   mundo viejo sin cambio en 10/10 y su sellado >= 95%.
5. Controles e I: control_revuelto y constante <= 70%
   en legalidad derivada; I, bytes que viajan, vida en
   etiquetas y determinismo identico declarados.

PARCIAL si cruzan 1 y 2. NEGATIVO en otro caso.
Veredicto honesto (veredicto). Riesgos: familia de
hipotesis dada (no inventa unidades desde cero); el pool
de candidatos lo genera el mundo y el activo elige donde
mirar, declarado; deriva de un solo peldano aunque
fuerte (forma de caja), derivas de dos peldanos no
medidas; 6x6, no 9x9; esto mide aprender la ley
viviendo, no tecnicas humanas de resolucion. Siguiente
pieza sin encolar: proponer las unidades desde relaciones
de conflicto sin familia declarada, y deriva de dos
peldanos con correccion por peldanos.

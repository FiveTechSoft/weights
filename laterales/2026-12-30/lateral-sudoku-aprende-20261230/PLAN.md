# Lateral Sudoku aprende: proceso de aprendizaje (2026-12-30)

Antonio el 2026-12-30 13:28 CET, sobre el modelo de
Sudoku de ayer: «y como podemos anadir ese proceso de
aprendizaje?», «pero relacionado con los sudokus para el
de sudokus?», «intentalo». Ayer la receta deduica sellado
pero el aprendizaje era una foto: 600 intentos pasivos y
eleccion final. Hoy se prueba el proceso entero, como el
nino: vivir sudokus, anotar la duda, elaborar la regla,
heredar sin revivir, y corregir solo el peldano rancio
cuando la ley deriva, con sellado nuevo en cada etapa.
Escala comun: **I = (retenido_ood% -
control_revuelto%) / bytes que viajan x 1000**.
metrica_secundaria: etiquetas de vida activa frente a
pasiva, etiquetas de correccion, digitos forzados y
curva de duda (hipotesis vivas por etiqueta);
umbral de metrica secundaria declarado en la puerta.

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

Sudoku 4x4, digitos 1-4. Ley inicial del mundo: filas,
columnas y cajas 2x2. El aprendiz NO conoce la ley: vive
intentos (tablero parcial de una solucion valida, celda
vacia, digito) y el mundo responde solo legal/ilegal.
Sin trampas: no ve la solucion completa ni las unidades;
solo anota intentos vividos y su respuesta.

Familia de hipotesis declarada (forma dada, limite
declarado como ayer): 8 conjuntos de unidades —solo
filas; solo columnas; filas+columnas; filas+cajas;
columnas+cajas; filas+columnas+cajas;
filas+columnas+cajas+diagonales; filas+columnas+
diagonales—. Cada hipotesis predice legal si el digito
no choca en sus unidades con lo ya puesto.

1. **Vivir anotando duda.** Pool de 2000 intentos
candidatos por semilla. La duda anotada es el numero de
hipotesis vivas (errores 0 en lo vivido) tras cada
etiqueta. Brazo activo: en cada paso pregunta el intento
donde las hipotesis vivas mas discrepan (maximiza el
minimo entre predicciones legal e ilegal; empate, el
primero del pool). Brazo pasivo: mismo pool en orden
aleatorio. Ambos paran al quedar una hipotesis viva;
se cuentan etiquetas hasta duda 1.
2. **Elaborar la regla.** La hipotesis viva unica es la
regla elaborada; se anota si es la verdadera y con
cuantas etiquetas y que curva de duda.
3. **Heredar.** El heredero recibe solo el artefacto de
8 bytes que viajan (lado, alto caja, ancho caja, mascara
de unidades, digitos, version, duda final, log2 de
etiquetas de vida), sin ningun intento vivido, 0
etiquetas propias. Responde sellado nuevo de semillas
distintas: legalidad balanceada (300 legal / 300 ilegal
por semilla, tableros densos de 11-12 celdas puestas) y
digitos forzados en 100 puzles por semilla con solucion
unica verificada por el oraculo. retenido_ood sellado e
identico entre brazos por semilla.
4. **Corregir el peldano rancio.** La ley deriva a
Sudoku X: se anaden las dos diagonales, lo demas igual.
El heredero congelado (sin correccion) se mide en
sellado X. Correccion de un solo peldano: candidatas =
regla heredada y sus 4 vecinas de un bit (apagar filas,
apagar columnas, apagar cajas, encender diagonales);
preguntas activas donde las candidatas vivas discrepan,
maximo 48 etiquetas, hasta una viva; se adopta solo si
la viva unica difiere, si la viva es la heredada hay
rollback (no se toca nada). Los demas peldanos quedan
congelados exactos: solo puede cambiar un bit.
Control de rollback: la misma correccion ofrecida en el
mundo viejo sin deriva debe no cambiar la regla.
Brazo reaprender todo: vida activa desde cero en mundo
X con la familia entera, etiquetas contadas, solo como
coste de comparacion.
5. **Controles.** control_revuelto: mismos 8 bytes con
la geometria de celdas permutada al azar por semilla,
medido en sellado X corregido; constante: clase
mayoritaria (legalidad balanceada, 50% esperado);
sin correccion y pasivo arriba. controles todos
declarados. Presupuesto de bytes: artefacto, heredero y
revuelto declaran los mismos 8 bytes que viajan; la
vida y las etiquetas se cuentan aparte, no viajan.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas, umbral_numerico
en cada clausula:
1. Duda: hipotesis vivas iniciales > 1 y finales = 1 con
   la regla verdadera en 10/10 semillas; etiquetas
   activas medias <= 100 y <= 50% de las pasivas.
2. Herencia: heredero con 0 etiquetas propias,
   retenido_ood legalidad mundo viejo >= 95% y digitos
   forzados >= 95%.
3. Deriva y correccion: corregido en sellado X
   legalidad >= 95% y digitos forzados X >= 90%; sin
   correccion al menos 10 puntos por debajo del
   corregido en legalidad X (la deriva duele de verdad).
4. Coste y rollback: etiquetas de correccion medias
   <= 48, solo un bit cambiado en 10/10, rollback en
   mundo viejo sin cambio en 10/10 y su sellado >= 95%.
5. Controles e I: control_revuelto y constante <= 65%
   en legalidad X; I, bytes que viajan, vida en
   etiquetas y determinismo identico declarados.

PARCIAL si cruzan 1 y 2. NEGATIVO en otro caso.
Veredicto honesto (veredicto). Riesgos: familia de
hipotesis dada (no inventa unidades desde cero, como
ayer); el pool de candidatos lo genera el mundo y el
activo elige donde mirar, declarado; deriva de un solo
bit (diagonales), derivas mayores no medidas; 4x4, el
9x9 ya escalo ayer como receta y no se remide; esto
mide aprender la ley viviendo, no tecnicas humanas de
resolucion. Siguiente pieza sin encolar: proponer las
unidades desde relaciones de conflicto sin familia
declarada, y deriva de dos bits con correccion por
peldanos.

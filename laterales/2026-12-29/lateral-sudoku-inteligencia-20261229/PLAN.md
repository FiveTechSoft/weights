# Lateral Sudoku inteligencia (2026-12-29)

Antonio el 2026-12-29 10:31 CET: «sudokus». Escala comun
de hoy: **I = (retenido_ood% - control_revuelto%) / bytes
que viajan x 1000**, mas alcance = combinaciones
deducibles / bytes. Pregunta: de tableros vividos y
respuestas acepta/rechaza, sin trampas, emerge
organizacion que deduce tableros nunca vividos —legalidad
de una colocacion y digitos forzados de un puzle con
solucion unica— en Sudoku 4x4, y si la misma receta
escala a 9x9.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas.
Parada declarada: no se ajustan semillas ni umbrales tras
ver resultados; veredicto honesto. Retorno y correccion:
si una clausula no cruza, volver al ultimo positivo,
cambiar una cosa con puerta nueva declarada antes en
PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Mundo y brazos (declarado antes)

Sudoku 4x4, digitos 1-4, cajas 2x2 en el oraculo del
mundo. El aprendiz NO conoce las reglas: vive tableros
parciales generados de soluciones validas e intenta
colocaciones al azar en celdas vacias; el mundo responde
solo legal/ilegal (sin conflicto con lo ya puesto segun
la ley verdadera). Sin trampas: solo anota intentos
vividos (tablero, celda, digito, legal). No ve la
solucion completa ni las unidades.

Aprendiz: busca en una familia de hipotesis declarada
—conjuntos de unidades: solo filas; solo columnas;
filas+columnas; filas+columnas+cajas 2x2; lo anterior
+diagonales; filas+columnas+cajas 1x4; filas+columnas+
cajas 4x1; solo cajas 2x2— la que reproduce exactos los
intentos vividos; si varias, la de menos unidades y
luego orden declarado. Forma de familia dada, valores
descubiertos de la propia vida; limite declarado.
Artefacto que viaja: hipotesis codificada en 6 bytes
(lado, alto caja, ancho caja, mascara unidades, digitos,
version). control_revuelto: mismos 6 bytes con la
geometria de celdas permutada al azar por semilla
(posiciones barajadas al aplicar las unidades).
constante: clase mayoritaria vivida. Tabla que memoriza:
guarda intentos vividos empaquetados (10 bytes por
intento: tablero 8 + celda/digito/legal 2) y ante lo no
visto responde la clase mayoritaria; bytes declarados a
igual contabilidad. Presupuesto de bytes: revuelto y
artefacto declaran los mismos bytes que viajan.
metrica_secundaria: deduccion de puzles sellados con
solucion unica (4x4 quitando celdas y 9x9 con la misma
receta escalando caja a 3x3), alcance teorico de
colocaciones tablero-celda-digito 5^16 x 16 x 4 y coste
de vida en intentos; umbral de metrica secundaria
declarado: se reporta con valores > 0, sin cruce en la
puerta salvo clausula 5.

Tareas selladas identicas entre brazos por semilla:
tableros de semillas distintas, nunca vividos; preguntas
balanceadas legal/ilegal para legalidad exacta, y puzles
con solucion unica verificada por el oraculo para
digitos forzados (el brazo resuelve con sus unidades por
busqueda con propagacion; acierto por celda vacia contra
la solucion). Umbral_numerico en cada clausula.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas:
1. retenido_ood legalidad >= 95% balanceado.
2. retenido_ood digitos forzados 4x4 >= 95%.
3. control_revuelto y constante <= 65% en legalidad y
   en digitos forzados.
4. tabla que memoriza <= 65% en legalidad pese a viajar
   con >= 100x los bytes del artefacto.
5. I y alcance/byte declarados con bytes que viajan, vida
   en intentos, hipotesis elegida por semilla y escala
   9x9 reportada.
PARCIAL si cruzan 1 y 3. NEGATIVO en otro caso. Veredicto
honesto (veredicto). Riesgos: familia de hipotesis dada,
legalidad local sin unicidad en la vida, 9x9 solo como
escala de la receta y no aprendido de vida 9x9; Sudoku
real de periodico con tecnicas humanas queda fuera: esto
mide deducir la ley, no velocidad resolviendo. Siguiente
pieza sin encolar: proponer las unidades desde relaciones
de conflicto sin declarar la familia, y vida 9x9 directa.

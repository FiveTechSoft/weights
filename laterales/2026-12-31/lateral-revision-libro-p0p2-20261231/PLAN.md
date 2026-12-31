# Lateral revision del libro P0-P2 (2026-12-31)

Antonio el 2026-12-31 05:39 CET, ante la revision externa
del libro WSP-Lang pegada en el chat: «ambas opciones»
(lanzar P0-P2 con puerta y MCP, y actualizar el libro; esta
pieza es P0-P2). La revision dice, y aceptamos como hipotesis
a medir: P0 imprint_batch invierte una matriz M x M cuando el
rango de las claves es d_ff=128, la forma dual invierte
128 x 128 con la misma solucion regularizada; P1 el sudoku
100/100 usa siempre los mismos nueve conjuntos de ocho
digitos, demuestra permutaciones nuevas, no simbolos ni
conjuntos nuevos; P2 falta medir interferencia acumulativa
hasta 10.000 asociaciones. Escala comun: **I =
(retenido_ood% - control_revuelto%) / bytes que viajan x
1000**, presupuesto de bytes a igual coste declarado entre
brazos (bytes que viajan = bytes del fichero de pares de
cada brazo, contados enteros). metrica_secundaria: tiempo
CPU, memoria de la matriz de Gram, rango efectivo, valores
singulares, error de reconstruccion, margen, retencion por
checkpoint; umbral de metrica secundaria declarado en la
puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto
(todo vive en scratch con rutas absolutas; ningun paso
escribe en el repo), sin tocar roadmap,
tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio antes de
medir y para trabajo real: validate_plan kind='lateral'
sobre este plan antes de medir, server_info y round_status
de solo lectura, y check_program, compile_program y
run_program sobre el .wspl del brazo principal P1: mcp.
Checkpoint: results.json y la evidencia MCP en
mcp_evidence.json. Presupuesto CPU segundos: P0 M hasta
3000 con 3 repeticiones de tiempo, P1 900 pares y 100
selladas por familia, P2 10.000 prompts con claves extraidas
una vez (las claves de la capa 1 no cambian al escribir en
mlp_out de la capa 1) y evaluacion vectorizada exacta
verificada contra generate en una muestra. Semillas nuevas
declaradas en el codigo, determinismo repetido en P1.
Parada declarada: no se ajustan semillas, brazos ni umbrales
tras ver resultados; veredicto honesto (veredicto). Retorno
y correccion: si una clausula principal no cruza, volver al
ultimo positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md, validada con MCP antes de
medir la correccion, y repetir sin mover esta puerta.

## P0: forma dual de imprint_batch (declarado antes)

Actual en engine/nanowsp_runtime.py: X_pinv = (X^T X +
lambda I_M)^-1 X^T con lambda=1e-4, delta = eta Y X_pinv,
inversion explicita M x M. Dual propuesta por la revision:
delta = eta Y X^T (X X^T + lambda I_d)^-1, d=d_ff=128,
resuelta con solve lineal sin inversion explicita. Es la
identidad push-through: la misma solucion regularizada, no
la pseudoinversa de Moore-Penrose sin regularizar (precision
de la revision que el libro debe corregir). Medicion:
claves sinteticas unitarias d=128, M en {10,100,900,3000},
Y 64 x M, eta=5, lambda=1e-4, en float64 y float32;
diferencia maxima y relativa de Frobenius entre delta
primal y dual, tiempo mediano de 3 repeticiones, bytes de
la matriz de Gram. Y claves reales: los 900 pares sudoku
del libro extraidos de un NanoWSP semilla 42 capa 1;
delta primal y dual, predicciones selladas identicas o no,
rango efectivo y valores singulares de X, error de
reconstruccion ||delta X - eta Y||/||eta Y||, margen medio
entre el caracter correcto y el segundo candidato.

## P1: sudoku con simbolos y conjuntos nuevos (antes)

Brazo principal identico al libro: NanoWSP semilla 42,
imprint_batch 900 pares codificacion conjunto (8 digitos
presentes barajados + '=', objetivo el digito que falta,
100 por respuesta, eta=5, capa 1), programa .wspl real
ejecutado via MCP. Selladas 100 por familia, permutaciones
nunca impresas, solape de prompts con imprint = 0 en cada
familia: A mismos nueve conjuntos digitos 1-9 (replicacion
del libro); B simbolos renombrados letras a-i (presentes 8
letras, objetivo la que falta) sin reimprimir; C
cardinalidades variables digitos, universos 1..n con n en
{5,6,7,8,10} (n=10 es 0-9, presentes 9), objetivo el que
falta en su universo, sin reimprimir; D alfabeto retenido
mayusculas A-I, nunca impreso en ningun brazo, solo se
declara. Controles todos declarados: control_revuelto
mismos 900 pares con objetivo permutado fijo +1 mod 9 a
igual coste de bytes, base sin imprint, constante digito 1.
retenido_ood = acierto sellado familia A del brazo
principal.

## P2: memoria acumulativa hasta 10.000 (antes)

10.000 asociaciones aleatorias declaradas: prompt 6
caracteres alfanumericos unicos semilla fija + '>', objetivo
digito 1-9 pseudoaleatorio semilla fija (memoria, no regla:
el objetivo no es funcion deducible del prompt). Impresion
acumulativa por lotes de 100 con la forma dual P0, eta=5,
lambda=1e-4, capa 1, sin reimprimir lotes anteriores.
Checkpoints acumulados {100,500,1000,2000,5000,10000}:
retencion de las primeras 100, retencion de una muestra
estratificada de 500 de lo ya impreso, acierto del lote
recien impreso. Segundo orden de insercion declarado
(permutacion semilla distinta) con la misma curva de
primeras 100. Controles: base sin imprint y constante en
las primeras 100, y control_revuelto de objetivos en el
primer lote a igual coste. Evaluacion vectorizada exacta
(logits desde residual, norma oculta y delta total)
verificada contra generate en 50 prompts antes de usarla.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula:
1. MCP: validate_plan valido antes de medir y
   check_program, compile_program y run_program con ok en
   el .wspl principal P1, evidencia guardada.
2. P0 equivalencia: diferencia relativa de Frobenius dual
   vs primal <= 1e-9 en float64 y <= 5e-3 en float32 para
   todo M; bytes de Gram dual < primal en M=900; tiempo
   mediano dual < primal en M=3000; predicciones selladas
   identicas 100/100 con claves reales.
3. P1 principal: familia A retenido_ood >= 95% y familias
   B y C >= 80% sin reimprimir, solape 0; controles
   control_revuelto <= 30%, base <= 30%, constante <= 20%
   en familia A a igual coste; I y determinismo identico
   declarados.
4. P2 principal: retencion primeras 100 >= 90% tras 1000
   acumuladas y >= 50% tras 10.000, en ambos ordenes;
   controles base y constante <= 20% en primeras 100.

PARCIAL si cruzan 1 y 2 y al menos una correccion de P1 o
P2 declarada en PLAN-CORRECCION.md cruza su puerta, con los
limites del principal declarados tal cual. NEGATIVO en otro
caso. Riesgos: B y C pueden caer a azar porque los
embeddings de letras son aleatorios y sin relacion con los
digitos (ese es justo el punto de la revision); P2 puede
chocar con el muro de capacidad, delta es 64 x 128 = 8192
parametros para 10.000 asociaciones aleatorias, y la
retencion puede degradarse mucho antes de 10.000; la forma
dual no cambia la solucion, solo el coste. Siguiente pieza
sin encolar: composicion de reglas P3 (padre/abuelo) y
entrenamiento sintetico P4, solo si Antonio las lanza.

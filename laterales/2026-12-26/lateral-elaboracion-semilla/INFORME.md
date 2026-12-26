# Lateral elaboración en la semilla (2026-12-26): NEGATIVO en la puerta literal

Orden de Antonio: «Ok, adelante con las tres». Pieza: juntar los
ingredientes dentro del organismo de la semilla. Fuera de la cadena,
ronda 187 intacta, sin commit ni push, repo sin tocar (solo lectura).
Puerta declarada en `PLAN.md` antes de medir, con tres enmiendas de
mecanismo declaradas tras humo de cordura semilla 999 (fuera de puerta)
y revalidadas cada vez con el MCP real por stdio,
`validate_plan kind='lateral'` 17/17 (`mcp_validate.json`). Evidencia:
`experiment.py`, `results.json`, `ckpt.json`, `run.log`. CPU 828,5 s
de reloj con Pool(4), dentro del presupuesto declarado (<30 min).

## Base reproducida cifra a cifra

Organismo candidato ronda 186, su protocolo (entrenamiento mixto
2/bayas/3/bayas/4/5 epsilon 0,1; heredero/fresh epsilon 0,02; 1000
latidos; 60 semillas). Entrenamiento rerunado idéntico: muertes 0,017,
comidas 672,03, dolores 35,38, bytes 3021,4 media / 3024 máx. Brazo
pieza apagada reproduce la base 186 cifra a cifra (alive/comidas/
dolores exactos) en 60/60 semillas en bayas y en deriva larga. Las
cifras base por semilla salen del checkpoint de la ronda 186.

## Candidato

Capa en scratch sobre el organismo, sin tocar clases del repo: celdas
(lado x clase), dos códigos latentes con cuentas suaves por celda,
posterior anotando la duda (transición 0,02 por desenlace decisivo,
responsabilidad suave, tope 40), heredero nace de las cuentas de lado
heredadas reescaladas a total 10 por celda, fresh desde cero. Si
p(dolor|celda) >= 0,65, el lado opuesto se predice más seguro por
margen >= 0,25 y hambre <= 0,90, fuerza el rodeo. La capa no entra
entrenando (declarado); artefacto base + 17 B, máx 3041 B <= 4096.
Estructura dada declarada: dos códigos y forma celda x código; no la
ley, ni qué envenena por qué lado, ni que derive.

## Resultados (60 semillas, supervivencia % / comidas / dolores)

| mundo | base heredero | candidato heredero | dosis vetos |
|---|---|---|---|
| bayas | 100,0 / 119,50 / 0,52 | 100,0 / 119,50 / 0,52 | 0,0 |
| clase x lado | 95,0 / 84,35 / 2,45 | 95,0 / 84,35 / 2,45 | 0,0 |
| ley cambiante | 95,0 / 82,17 / 4,37 | 93,3 / 80,22 / 4,37 | 8,0 |
| dos veces | 95,0 / 79,42 / 6,25 | 95,0 / 79,42 / 6,25 | 0,05 |
| deriva vieja | 88,3 / 74,15 / 8,00 | 88,3 / 72,82 / 7,82 | 10,0 |
| **deriva larga** | **80,0 / 68,23 / 9,92** | **76,7 / 64,48 / 9,50** | 16,6 |
| nivel 4 | 100,0 / 110,75 comidas | idéntico | 0,0 |
| nivel 5 | 100,0 / 91,08 comidas | idéntico | 0,0 |

Fresh deriva larga: base 88,3 / 75,63 / 10,25; candidato 86,7 /
74,72 / 9,88, dosis 9,3. Fresh deriva vieja: 96,7 / 82,55 / 7,77 ->
96,7 / 82,42 / 7,67. Fresh bayas idéntico (53,3 / 60,70 / 1,93).
Herencia: valor200 heredero candidato 22,933 = base, >= fresh
candidato 6,233. Bytes máx 3041.

Controles y ablaciones (heredero, deriva larga): constante 3,3 /
0,75 / 0,97 dosis 252,7; revuelto 66,7 / 41,90 / 8,25 dosis 144,2
(nivel 5: 100,0 / 58,45); sin inferencia fuerte (un código) 51,7 /
37,25 / 5,67 dosis 182,1; sin contexto (solo clase) 28,3 / 19,77 /
3,85 dosis 199,7. Ningún control cruza la cláusula cuello.

## Puerta literal: NEGATIVO

Cláusula cuello no cruzada: dolores bajan solo 0,42 heredero
(9,92 -> 9,50, pedía >= 1,0) y 0,37 fresh (10,25 -> 9,88), por debajo
incluso del 0,5 de PARCIAL, y cobran supervivencia (80,0 -> 76,7 y
88,3 -> 86,7) y comidas heredero (-3,75, margen -2,0). No-regresión
del resto sí: bayas, clase x lado, dos veces, niveles 4/5 idénticos
(dosis 0); cambiante -1,7 puntos supervivencia y -1,95 comidas dentro
de margen; deriva vieja supervivencia igual, dolores -0,18, comidas
-1,33; herencia y bytes cruzan; controles limpios. Pero PARCIAL
exigía bajar >= 0,5 sin cobrar supervivencia: no se cumple.

## Mecanismo medido de por qué no paga aquí

La capa solo se activa donde la ley cambia (dosis 0 en bayas, clase x
lado, niveles; 8-17 en cambiante/derivas, y solo en 18/60 semillas en
deriva larga heredero, 10/60 fresh; en 46/60 semillas heredero los
dolores son idénticos a la base). Cuando actúa, compra dolores con
comidas y supervivencia, el mismo cuello de la cadena: las ablaciones
con dosis ~180-200 bajan dolores a 3,85-5,67 pero desploman
supervivencia a 28,3-51,7%. Rodear evita el dolor presente y cobra el
tiempo/hambre del rodeo; la posterior con margen hace la dosis
pequeña y tardía, pero no cambia el tipo de cambio. Además la capa
mira la misma evidencia que ya miran las cuentas de lado de la base
(own_side_counts): el segundo código no identifica el régimen antes
que la propia base (posterior final media del código 0: 0,112, sí
cambia de código, pero tarde o sin ventaja de acción). En los mundos
de alias la elaboración creaba información nueva (el código que la
tabla no tenía); aquí la información ya estaba elaborada por 50 rondas
de piezas, y añadir otra elaboración sobre la misma evidencia solo
reprecia el trueque dolores/supervivencia.

## Límites honestos

Subconjunto de la puerta, no la entera completa (no se midieron puerta
77, invertido, side_flip, fresh en varios mundos; declarado en el
plan). La capa no entra entrenando ni hereda cuentas propias de
entrenamiento: nace de las cuentas de lado heredadas. Una sola forma
de capa (veto/rodeo por posterior de dos códigos); no prueba que toda
elaboración simbólica falle en la semilla, prueba que esta, sobre esta
evidencia y con esta acción, no paga. Humo semilla 999 usado para tres
enmiendas de mecanismo declaradas antes de la puerta; ningún parámetro
ajustado tras ver la puerta.

## Siguiente pieza propuesta (sin encolar, la cadena elige)

No llevar esta capa a la cadena. Si la elaboración ha de pagar en la
semilla, necesita información que la base no tenga ya elaborada o una
acción que no sea rodear: p. ej. códigos sobre contextos que la base
no separa (historia más larga que lado x clase, o símbolos del almacén
agrupados por intercambiabilidad vivida) con la misma puerta, o usar
la posterior para escribir/olvidar cuentas (qué régimen manda) en vez
de para vetar acciones. Cada una con su puerta declarada; nada
encolado.

# Segunda correccion revision libro (2026-12-31)

Retorno y correccion tras PLAN-CORRECCION.md, puerta no
movida: C0 cruzo entero (dual float64 rel <= 3,1e-9,
parcheado en scratch 100% sellado A, ruido 1% sin caer);
C1 A=97 B=99 C=97 pero solape de selladas C con la
impresion mixta = 17, clausula solape 0 no cruza, fuga de
medicion en cardinalidades pequenas; C2 reensayo primeras
100 orden1 38% a 1000 y 13% a 10.000, orden2 33% y 14%,
mejor que el principal pero clausula 15% a 10.000 no
cruza y la norma de delta se desploma 472 -> 28 al crecer
M, la senal compite con el residual base; C3 abuelo
sellado de un paso 0% con acierto sobre lo impreso 100%,
un delta lineal memoriza relaciones y no las compone en
un solo forward. Una cosa cambiada por pieza, puerta
nueva declarada aqui antes de medir, validada con MCP
validate_plan kind='lateral' antes de medir: mcp. Fuera
de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo intacto.
Escala comun: **I = (retenido_ood% - control_revuelto%) /
bytes que viajan x 1000**, presupuesto de bytes a igual
coste declarado entre brazos. metrica_secundaria:
retencion por checkpoint, norma delta; umbral de metrica
secundaria en la puerta. Checkpoint:
results-correccion2.json. Presupuesto CPU segundos:
claves P2 reextraidas una vez, resto miniaturas, semillas
declaradas, determinismo repetido en C1. Parada declarada:
si esta correccion no cruza, veredicto honesto PARCIAL con
el muro declarado, no se sigue ajustando en esta pieza
(veredicto). Controles todos declarados: control_revuelto
a igual coste, base, constante donde aplique.

## Cambios unicos

C1: solo la medicion, selladas C regeneradas con la misma
secuencia aleatoria declarada saltando todo prompt
impreso en la mixta, mismo delta mixto sin reimprimir;
A y B se redeclaran con su solape 0 ya medido.
retenido_ood = media A, B, C corregida.
C2: solo eta del reensayo conjunto, 5 -> 50, mismos
datos, ordenes, lambda y checkpoints; delta escala y la
senal deja de competir con el residual base.
C3: solo la interrogacion, dos pasos con el mismo delta:
preguntar «xP=» al modelo, con su respuesta preguntar
«respuestaP=», respuesta final abuelo; composicion por
iteracion declarada, atribucion modelo mas arnes que
itera, no un solo forward. control_revuelto en dos pasos
con el delta revuelto de la correccion anterior.

## Puerta correccion2 (antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula:
1. MCP validate_plan de este plan valido antes de medir.
2. C1: C corregida >= 90% con solape 0 y media ABC
   >= 90%, control_revuelto media <= 30%.
3. C2: eta=50 primeras 100 >= 35% a 1000 y >= 15% a
   10.000 en orden 1, y mejor que el principal en ambos
   checkpoints en ambos ordenes.
4. C3: abuelo sellado en dos pasos >= 90% y
   control_revuelto en dos pasos <= 30%.

PARCIAL si cruzan 1 y al menos dos de 2-4. NEGATIVO en
otro caso. Riesgos: eta=50 puede amplificar tambien el
ruido entre asociaciones y no rescatar 10.000, muro de
capacidad de 8192 parametros; C corregida puede bajar al
quitar las 17 filtradas; C3 en dos pasos es trivial si
las relaciones padre estan memorizadas, su valor es
separar memoria composable por iteracion de composicion
en un forward, no demostrar lo segundo. Siguiente pieza
sin encolar: composicion en dos capas dentro del forward
y entrenamiento sintetico iterativo, solo si Antonio las
lanza.

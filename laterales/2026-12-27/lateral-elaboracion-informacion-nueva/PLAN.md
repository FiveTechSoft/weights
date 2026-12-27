# Lateral elaboración con información nueva en la semilla (2026-12-27), puerta declarada antes de medir

Orden de Antonio 2026-12-27 06:39 CET: «Lanza las tres en paralelo».
Pieza 2 de 3: elaboración con información nueva en la semilla. Fuera de
la cadena, sin tocar la cadena ni la ronda 187, sin commit ni push,
nada encolado, repo intacto en solo lectura, sin tocar
tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto y sin versionar. Todo el trabajo en este
scratch. MCP real del repo (engine/wsplang_mcp_server.py) usado por
stdio con validate_plan kind='lateral' antes de medir; propuesta de
mejora en MCP-PROPUESTA.md si el uso revela algo. Checkpoint:
ckpt.json por bloques de semillas y results.json al cerrar. Parada
declarada: ningún parámetro de la capa (umbral de escritura 0,85,
enfriamiento 20 desenlaces decisivos, transición 0,02, tope de
cuentas 40, reescalado heredado a total 10) se ajusta tras ver
resultados de la puerta; incidentes se declaran. Veredicto
POSITIVO/PARCIAL/NEGATIVO contra la puerta literal, sin moverla.

## Pregunta e hipótesis

Ayer la elaboración en la semilla fue NEGATIVO: dolores −0,42 cobrando
supervivencia, porque la capa miraba la misma evidencia que las cuentas
lado×clase de la base y su acción (vetar/rodear) reprecia el trueque
dolores/supervivencia. Hipótesis de hoy, dos cambios declarados a la vez
y separados por ablaciones:

1. Información nueva: el ORDEN de la secuencia de desenlaces decisivos.
   Las cuentas own_side_counts de la base son acumulativas por celda
   (lado×clase) y pierden el orden; agrupar contextos por
   intercambiabilidad sobre la historia decisiva —qué celdas han dolido
   o alimentado últimamente, en qué orden— distingue el régimen vigente
   antes que los totales. La capa mantiene dos códigos latentes
   (regímenes) con cuentas suaves por celda y una posterior que anota
   la duda, actualizada desenlace a desenlace sobre la secuencia
   completa: el contexto de cada predicción es la historia decisiva
   entera comprimida en la posterior, más largo que lado×clase.
2. Acción nueva: la posterior ESCRIBE/OLVIDA cuentas en vez de vetar.
   Cuando la posterior del código contrario al vigente llega a >= 0,85
   (y han pasado >= 20 desenlaces decisivos desde la última escritura),
   la capa escribe el régimen en la base: intercambia las cuentas de
   clase dentro de cada lado en own_side_counts (la ley invertida es el
   espejo por clase) y parte por la mitad las cuentas intercambiadas
   (olvidar la certeza vieja), y la posterior pasa a [0,85; 0,15] a
   favor del código nuevo. Sin rodeo forzado: no se cobra tiempo ni
   hambre por evitar; decide la base con cuentas ya reescritas.

Si la información nueva existe pero la acción la desperdicia, la
ablación con veto lo mostrará; si la acción es buena pero no hay
información nueva, el diagnóstico prequential (abajo) y el control
revuelto lo mostrarán.

## Diagnóstico de información (declarado, no es la puerta)

Sobre la secuencia decisiva registrada en el brazo pieza apagada de
deriva larga heredero (la vida de la base sin tocar), puntuación
prequential (predecir cada desenlace solo con el pasado): log-loss
media por desenlace de (a) modelo celda acumulativa —cuentas
lado×clase con Laplace, sin orden— frente a (b) modelo posterior de
secuencia —dos códigos con cuentas suaves y posterior, el de la capa—.
Si (b) < (a), la secuencia contiene información que la celda
acumulativa no tiene, en la vida real de la base. Se declara también
la exactitud de predicción de dolor de ambos. Este diagnóstico no
mueve la puerta; sirve para decir, si el veredicto es NEGATIVO, si la
información nueva existía o no y dónde se perdió.

## Base reproducida

Organismo candidato ronda 186
(HeirRepeatHurtBonusBitIdentityStoreOrganism), protocolo de su demo:
entrenamiento mixto 2/bayas/3/bayas/4/5, epsilon 0,1, 1000 latidos por
mundo; heredero de bytes y fresh epsilon 0,02, 1000 latidos, mundos
con semilla 86000+seed (nivel 5: 50000+5000+seed), 60 semillas.
Cifras base por semilla del checkpoint de la ronda 186
(round186/ckpt186.json); brazo pieza apagada rerunado en bayas y
deriva larga heredero debe reproducir la base cifra a cifra
(alive/comidas/dolores exactos 60/60). Cuello: deriva larga heredero
80,0 % supervivencia, 68,23 comidas, 9,92 dolores; fresh 88,3 %,
75,63, 10,25. La capa no entra entrenando (declarado, como ayer):
nace de las cuentas heredadas reescaladas a total 10 por celda en el
código 0, código 1 uniforme [2,2], posterior [0,9; 0,1]; fresh desde
cero [1,1] en ambos códigos. Held-out OOD: mundos de evaluación con
semilla 86000+seed nunca vividos en entrenamiento, como en la cadena.

## Candidato y brazos de comparación

Envoltura en scratch sin tocar clases del repo. Contexto observable:
celda (lado sentido × clase sentida) sin peligro, más la historia
decisiva en la posterior. Estructura dada declarada: dos códigos
latentes, forma celda×código, y que escribir el régimen es intercambiar
clase dentro de lado partiendo por la mitad; no se da la ley, ni qué
clase envenena por qué lado, ni que derive, ni cuándo. Bytes que
viajan: artefacto base + 17 bytes de capa (16 cuentas capadas a 255 +
posterior cuantizado), máximo 4096, contados del artefacto real.

Brazos:
- base: organismo 186 heredero y fresh, cifras del checkpoint 186.
- candidato: base + capa con escritura, heredero en bayas, deriva
  vieja, deriva larga y nivel 5; fresh en deriva larga.
- pieza apagada: envoltura con la capa apagada, heredero en bayas y
  deriva larga; control de reproducción cifra a cifra 60/60, y su
  secuencia decisiva alimenta el diagnóstico de información.
- constante: control constante, escribe el intercambio cada 20
  desenlaces decisivos sin mirar la posterior, heredero en deriva
  larga; no debe cruzar la cláusula cuello.
- revuelto: control revuelto/shuffled, la posterior se actualiza con
  la celda permutada (lado,clase)->(clase,lado) pero la escritura es la
  misma, heredero en deriva larga; no debe cruzar la cláusula cuello.
- ablación veto: misma posterior de secuencia, acción de ayer
  (forzar rodeo si p(dolor)>=0,65, margen>=0,25 frente al lado opuesto,
  hambre<=0,90) en vez de escribir, heredero en deriva larga. Separa
  la acción nueva de la información nueva.
- ablación sin orden: posterior actualizada solo con los totales
  acumulativos por celda (sin secuencia: la verosimilitud usa las
  cuentas totales de la vida hasta ahora, no el desenlace a desenlace),
  misma escritura, heredero en deriva larga. Separa el orden de las
  meras cuentas.

## Puerta (declarada antes de medir, no se mueve)

Umbral numérico principal, cláusula cuello (deriva larga, heredero y
fresh):
1. Dolores candidato <= dolores base − 1,0 en heredero y en fresh
   (9,92 -> <=8,92; 10,25 -> <=9,25). Métrica secundaria con umbral:
   comidas candidato >= comidas base − 2,0 en ambos brazos.
2. Supervivencia deriva larga candidato >= base en heredero (80,0 %)
   y fresh (88,3 %): bajar dolores sin cobrar supervivencia.
No-regresión en el subconjunto medido:
3. Bayas y deriva vieja heredero: supervivencia >= base − 3,3 puntos,
   comidas >= base − 3,0, dolores <= base + 1,0. Bayas heredero
   supervivencia >= 98,3 %.
4. Nivel 5 comidas >= 90 y >= base − 0,5 (91,08).
5. Bytes artefacto candidato <= 4096 en las 60 semillas.
6. Controles: pieza apagada = base cifra a cifra 60/60 en bayas y
   deriva larga; constante y revuelto no cumplen a la vez dolores
   <= base − 1,0 y supervivencia >= base en deriva larga heredero.
POSITIVO si todo. PARCIAL si la cláusula cuello se cumple a medias
(dolores bajan >= 0,5 en ambos brazos sin cobrar supervivencia, o
cláusula 1 entera en un solo brazo) y no hay regresión mayor que el
doble de los márgenes en ninguna cláusula 3–5. NEGATIVO en otro caso.
Riesgos: escribir puede oscilar entre regímenes y destrozar cuentas
buenas (el enfriamiento y el umbral 0,85 lo acotan, dosis de
escrituras contada); intercambiar clase puede no ser el espejo que la
base espera en todos los mundos; la posterior puede llegar tarde o no
llegar nunca a 0,85 (dosis ~0 también es resultado y se declara); en
bayas/nivel 5 la escritura puede interferir donde no hay deriva.
Presupuesto CPU declarado: objetivo < 30 min de reloj con Pool(4),
checkpoint por bloques de 5 semillas.

## Límites declarados de antemano

Subconjunto de la puerta entera (bayas, deriva vieja, deriva larga,
nivel 5, bytes; no clase×lado, cambiante, dos veces, nivel 4,
herencia valor200), por eso no se llama puerta entera completa. La
capa no entra entrenando. No demuestra lenguaje ni escala. Siguiente
pieza se propone sin encolar nada en la cadena; la cadena elige.

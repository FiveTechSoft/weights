# Lateral acción graduada en la semilla (2026-12-27), puerta declarada antes de medir

Orden de Antonio 2026-12-27 11:58 CET: «Usa agentes y exploralo»,
pieza 3 de 3 en paralelo. Fuera de la cadena, ronda 187 intacta,
sin commit ni push, nada encolado, repo intacto en solo lectura, sin
tocar tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto y sin versionar. Todo el trabajo en este
scratch. MCP real del repo (engine/wsplang_mcp_server.py) usado por
stdio con validate_plan kind='lateral' antes de medir; propuesta de
mejora en MCP-PROPUESTA.md si el uso revela algo. Checkpoint:
ckpt.json por bloques de semillas y results.json al cerrar. Parada
declarada: ningún parámetro de la capa (dosis máxima 0,3, transición
0,02, tope de cuentas 40, reescalado heredado a total 10, umbral de
las ablaciones veto/escritura/olvido 0,65/0,85/0,85 y enfriamiento
20) se ajusta tras ver resultados de la puerta; incidentes se
declaran. Veredicto POSITIVO/PARCIAL/NEGATIVO contra la puerta
literal, sin moverla.

## Pregunta e hipótesis

Hoy la elaboración con información nueva fue NEGATIVO: la posterior
de secuencia predice el dolor 82,0 % frente a 48,2 % de la celda
acumulativa sin orden (la información nueva existe), pero escribir/
olvidar cuentas subió dolores heredero 9,92 -> 15,13 y vetar cobraba
supervivencia (76,7 % frente a 80,0 %). Hipótesis: la acción debe ser
graduada y reversible sobre la decisión, proporcional a la duda del
régimen, sin destrozar el estado que la base ya elaboró. Candidato:
la misma posterior de secuencia de dos códigos, y su única acción es
rebajar el bonus de la regla (kind_bit_bonus) en proporción a la
probabilidad del régimen contrario: factor = 1 - 0,3 * post_contraria,
entre 1,0 (régimen vigente seguro) y 0,7 (contrario seguro, la dosis
que la ronda 184 ya midió útil tras doler, aquí graduada por duda y
no por dolor). Sin rodeo forzado, sin reescribir cuentas, reversible
latido a latido: si la posterior vuelve, el factor vuelve. Dosis
pequeña declarada: máxima rebaja 30 %, contada como pasos decisivos
con factor < 0,9 y factor medio en sentidos decisivos.

Información nueva frente a la base: el orden de la secuencia decisiva,
comprobado hoy con diagnóstico prequential (log-loss 0,5024 posterior
de secuencia frente a 1,5954 celda acumulativa, 4.689 desenlaces);
esta lateral no repite el diagnóstico, lo hereda como control de que
la información sigue ahí, y separa información de acción con las
ablaciones veto y escritura (misma información, acciones viejas) y
revuelto (misma acción graduada, información permutada).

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
75,63, 10,25. La capa no entra entrenando (declarado): nace de las
cuentas heredadas reescaladas a total 10 por celda en el código 0,
código 1 uniforme [2,2], posterior [0,9; 0,1]; fresh desde cero
[1,1] en ambos códigos. Held-out OOD: mundos de evaluación con
semilla 86000+seed nunca vividos en entrenamiento, como en la cadena.

## Candidato y brazos de comparación

Envoltura en scratch sin tocar clases del repo. Contexto observable:
celda (lado sentido × clase sentida) sin peligro, más la historia
decisiva en la posterior. Estructura dada declarada: dos códigos
latentes, forma celda×código, y que rebajar el bonus de la regla en
proporción a la duda es la acción; no se da la ley, ni qué clase
envenena por qué lado, ni que derive, ni cuándo. Bytes que viajan:
artefacto base + 17 bytes de capa (16 cuentas capadas a 255 +
posterior cuantizado), máximo 4096, contados del artefacto real.

Brazos:
- base: organismo 186 heredero y fresh, cifras del checkpoint 186.
- candidato: base + acción graduada, heredero en bayas, deriva
  vieja, deriva larga y nivel 5; fresh en deriva larga.
- pieza apagada: envoltura con la capa apagada, heredero en bayas y
  deriva larga; control de reproducción cifra a cifra 60/60.
- constante: control constante, factor fijo 0,85 (dosis media sin
  mirar la posterior) en todo sentido, heredero en deriva larga; no
  debe cruzar la cláusula cuello.
- revuelto: control revuelto/shuffled, la posterior se actualiza con
  la celda permutada (lado,clase)->(clase,lado) y el factor graduado
  sale de esa posterior, heredero en deriva larga; no debe cruzar la
  cláusula cuello.
- ablación veto: misma posterior de secuencia, acción de ayer
  (forzar rodeo si p(dolor)>=0,65, margen>=0,25 frente al lado
  opuesto, hambre<=0,90), heredero en deriva larga.
- ablación escritura: misma posterior, acción de hoy temprano
  (intercambiar clase dentro de lado y partir por la mitad al llegar
  post_contraria>=0,85, enfriamiento 20), heredero en deriva larga.
- ablación solo olvidar: misma posterior, al llegar
  post_contraria>=0,85 (enfriamiento 20) parte por la mitad las
  cuentas own_side_counts sin intercambiar y la posterior pasa a
  [0,85; 0,15] a favor del código nuevo, heredero en deriva larga.

## Puerta (declarada antes de medir, no se mueve)

Umbral numérico principal, cláusula cuello (deriva larga, heredero y
fresh):
1. Dolores candidato <= dolores base - 1,0 en heredero y en fresh
   (9,92 -> <=8,92; 10,25 -> <=9,25). Métrica secundaria con umbral:
   comidas candidato >= comidas base - 2,0 en ambos brazos.
2. Supervivencia deriva larga candidato >= base en heredero (80,0 %)
   y fresh (88,3 %): bajar dolores sin cobrar supervivencia.
No-regresión en el subconjunto medido:
3. Bayas y deriva vieja heredero: supervivencia >= base - 3,3 puntos,
   comidas >= base - 3,0, dolores <= base + 1,0. Bayas heredero
   supervivencia >= 98,3 %.
4. Nivel 5 comidas >= 90 y >= base - 0,5 (91,08).
5. Bytes artefacto candidato <= 4096 en las 60 semillas.
6. Controles: pieza apagada = base cifra a cifra 60/60 en bayas y
   deriva larga; constante y revuelto no cumplen a la vez dolores
   <= base - 1,0 y supervivencia >= base en deriva larga heredero.
POSITIVO si todo. PARCIAL si la cláusula cuello se cumple a medias
(dolores bajan >= 0,5 en ambos brazos sin cobrar supervivencia, o
cláusula 1 entera en un solo brazo) y no hay regresión mayor que el
doble de los márgenes en ninguna cláusula 3-5. NEGATIVO en otro caso.
Riesgos: la rebaja graduada puede ser demasiado pequeña para mover la
decisión (dosis contada; dosis ~0 también es resultado) o cobrar
comidas donde la regla era buena (bayas/nivel 5 lo vigilan); la
posterior puede llegar tarde; el factor actúa también donde el bonus
ya viene atenuado por las piezas 184-186 y puede componer de más.
Presupuesto CPU declarado: objetivo < 30 min de reloj con Pool(4),
checkpoint por bloques de 5 semillas.

## Límites declarados de antemano

Subconjunto de la puerta entera (bayas, deriva vieja, deriva larga,
nivel 5, bytes; no clase×lado, cambiante, dos veces, nivel 4,
herencia valor200), por eso no se llama puerta entera completa. La
capa no entra entrenando. Una sola forma graduada (factor lineal en
post_contraria, dosis máxima 0,3) sin ajustar tras ver la puerta. No
demuestra lenguaje ni escala. Siguiente pieza se propone sin encolar
nada en la cadena; la cadena elige.

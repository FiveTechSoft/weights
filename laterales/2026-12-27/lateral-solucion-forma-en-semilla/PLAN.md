# Lateral forma compilada con desconfianza en la semilla (2026-12-27), puerta declarada antes de medir

Orden de Antonio 2026-12-27 14:36 CET: «Lanza agentes que exploren
posibles soluciones», pieza 3 de 3 en paralelo. Fuera de la cadena,
ronda 187 intacta, sin commit ni push, nada encolado, repo intacto en
solo lectura, sin tocar tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto y sin versionar. Todo el trabajo en este
scratch. MCP real del repo (engine/wsplang_mcp_server.py) usado por
stdio con validate_plan kind='lateral' antes de medir; propuesta de
mejora en MCP-PROPUESTA.md si el uso revela algo. Checkpoint:
ckpt.json por bloques de semillas y results.json al cerrar. Parada
declarada: ningún parámetro (prior forma escrita 0,97, resto de familia
0,01 cada una, transición de régimen 0,02, tope de cuentas 40,
reescalado heredado a total 10, peso del bonus de forma 0,3) se ajusta
tras ver resultados de la puerta; incidentes se declaran. Veredicto
POSITIVO/PARCIAL/NEGATIVO contra la puerta literal, sin moverla.

## Pregunta e hipótesis

Compilar la forma paga en el mundo de alias (90 % a 200 experiencias,
42 B; diccionario no) y la simetría descubierta cruza roles al
98,54 %, pero en la semilla tres acciones sobre la información de
régimen fallaron hoy: vetar cobra supervivencia (76,7 % frente a
80,0 %), escribir cuentas cobra dolores (9,92 -> 15,13) y graduar el
bonus cobra ambas en heredero (75,0 %/11,23). Hipótesis: lo que falta
no es otra acción sobre el mando de la base, sino escribir la forma
de la ley como estructura del artefacto heredado: los dos regímenes
se relacionan por una permutación de celdas (lado x clase), los
valores son un solo conjunto elaborado viviendo, y el régimen
contrario se deriva de la forma sin aprenderlo celda a celda.
Desconfianza graduada: la forma escrita entra con prior 0,97 dentro
de una familia declarada de 4 formas (identidad, intercambiar clase,
intercambiar lado, intercambiar ambas); si la vida la contradice, la
posterior la corrige, como en compilar-forma (forma errónea obedecida
26,7 %, con desconfianza 91,8 %).

Candidato: artefacto heredado = bytes base 186 + 1 byte de forma
escrita + 8 bytes de valores (cuentas comer/doler por celda,
reescaladas a total 10 al nacer de bytes; fresh [1,1]) + posterior
sobre formas y régimen cuantizada. Valores elaborados viviendo:
cuentas suaves por celda actualizadas con la posterior conjunta
(forma, régimen); en régimen contrario la celda c lee los valores de
la celda permutada por la forma. Acción: el bonus de clase existente se reescala por
share_forma / share_clase (ratio capado a [-1,1]; si share_clase es 0
el bonus queda como la base), donde share_forma = 1 - 2 * p_dolor
mezcla posterior sobre formas y regímenes de la celda sentida. Misma
escala que la base (peso 0,3) y mismas atenuaciones 184-186: la forma
no añade otra mano sobre el mando, sustituye la señal de clase por la
que deriva para el régimen contrario, con signo propio por celda.
Enmienda declarada antes de medir la puerta: el humo de cordura
semilla 999 fuera de puerta mostró que un bonus aditivo +0,3 *
share_forma duplica la señal, satura el argmax y derrota la sonda sin
salida (hambre creciente con clase mala sentida sin salida); se
enmienda a reescalado sin tocar puerta, umbrales ni parámetros, y se
revalida con MCP. Dosis contada: |share_forma| medio en sentidos decisivos,
pasos donde el signo de share_forma difiere del share de clase de la
base, posterior final de la forma escrita y del régimen contrario.

Estructura dada declarada: familia de 4 permutaciones, forma escrita
intercambiar clase con prior 0,97, dos regímenes con transición
0,02, forma celda x régimen. No se da ningún valor: qué clase
envenena por qué lado sale de las cuentas heredadas y de vivir; no se
da cuándo deriva ni cuánto. Held-out OOD: mundos de evaluación con
semilla 86000+seed nunca vividos en entrenamiento, como en la cadena.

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
75,63, 10,25. La capa no entra entrenando (declarado): nace en el
artefacto heredado con la forma escrita y valores de las cuentas
heredadas; fresh nace con forma escrita y valores uniformes.
Checkpoint por bloques de 5 semillas; presupuesto CPU declarado
objetivo < 30 min de reloj con Pool(4).

## Brazos de comparación

Envoltura en scratch sin tocar clases del repo. Contexto observable:
celda (lado sentido x clase sentida) sin peligro y desenlace decisivo
al moverse hacia lo sentido. Bytes que viajan: artefacto base + capa
contada del artefacto real, máximo 4096.

Brazos:
- base: organismo 186 heredero y fresh, cifras del checkpoint 186.
- candidato: forma intercambiar clase escrita con desconfianza
  graduada (prior 0,97, familia de 4), heredero en bayas, deriva
  vieja, deriva larga y nivel 5; fresh en deriva larga.
- pieza apagada: envoltura con la capa apagada, heredero en bayas y
  deriva larga; control de reproducción cifra a cifra 60/60.
- constante: control constante, forma y valores congelados al nacer
  (sin elaborar viviendo, posterior fija), heredero en deriva larga;
  no debe cruzar la cláusula cuello.
- barajado: control barajado/shuffled, la capa actualiza con la celda
  permutada (lado,clase)->(clase,lado) y el bonus sale de esa capa,
  heredero en deriva larga; no debe cruzar la cláusula cuello.
- forma errónea sin desconfianza: forma escrita intercambiar lado
  bloqueada (prior 1,0, familia de una), heredero en deriva larga.
- forma errónea con desconfianza: forma escrita intercambiar lado
  con prior 0,97 y familia de 4 que contiene la verdadera, heredero
  en deriva larga; la vida debe poder corregirla.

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
   deriva larga; constante y barajado no cumplen a la vez dolores
   <= base - 1,0 y supervivencia >= base en deriva larga heredero.
7. Desconfianza: forma errónea con desconfianza supera a forma
   errónea sin desconfianza en deriva larga heredero en dolores
   <= sin-desconfianza - 1,0 o supervivencia >= sin-desconfianza
   + 10 puntos.
POSITIVO si todo. PARCIAL si la cláusula cuello se cumple a medias
(dolores bajan >= 0,5 en ambos brazos sin cobrar supervivencia, o
cláusula 1 entera en un solo brazo) y no hay regresión mayor que el
doble de los márgenes en ninguna cláusula 3-5. NEGATIVO en otro caso.
Riesgos: el bonus de forma puede saturar el argmax como los bonus
anteriores (dosis contada); duplicar la señal de clase donde la base
ya acierta puede cobrar comidas en bayas/nivel 5 (cláusulas 3-4 lo
vigilan); la posterior de forma puede llegar tarde o la familia
contener la verdadera hace la desconfianza más fácil que en lenguaje;
valores heredados contaminados por alias entre mundos. Presupuesto
CPU declarado arriba, con checkpoint.

## Límites declarados de antemano

Subconjunto de la puerta entera (bayas, deriva vieja, deriva larga,
nivel 5, bytes; no clase x lado, cambiante, dos veces, nivel 4,
herencia valor200), por eso no se llama puerta entera completa. La
capa no entra entrenando. Una sola familia de formas y un solo peso
de bonus sin ajustar tras ver la puerta. La forma escrita es la
permutación verdadera de este mundo; en lenguaje lo realista es forma
parcial con excepciones. No demuestra lenguaje ni escala. Siguiente
pieza se propone sin encolar nada en la cadena; la cadena elige.

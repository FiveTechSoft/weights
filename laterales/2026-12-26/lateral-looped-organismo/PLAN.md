# Lateral looped-organismo (2026-12-26), puerta declarada antes de medir

Pieza 1 de Antonio «Lanza lateral looped y mejora MCP». Fuera de la cadena,
sin tocar la ronda 187 ni el repo, sin commit ni push, nada encolado.
Scratch propio; MCP real del repo (engine/wsplang_mcp_server.py) usado por
stdio con validate_plan kind='lateral' antes de medir, y propuesta de mejora
en MCP-PROPUESTA.md si el uso revela algo. Checkpoint reanudable:
results.json se escribe por tamaño y brazo según se mide.

## Elección de mundo: composición, no deriva larga

La candidata 1 del informe Looped WSP pide un bloque looped escrito como
pieza de composición: un paso de algoritmo en pesos, bucle hasta punto fijo,
en mundo de la semilla. Composición encaja porque la ley compone paso a paso
y cada bucle propaga el estado un paso, como la ola BFS del laberinto; la
deriva larga mezcla supervivencia, dosis y olvido, y oscurecería la
atribución de si el bloque looped compone o no. La supervivencia se mide
igual, traducida a episodios, pero la pregunta es componer fuera de tamaño.

## Mundo (solo en scratch)

Sendero de L signos sentidos uno a uno; cada signo es una función
f en {const0, const1, identidad, flip}, codificada (a,b) con
f(x) = a XOR (b AND x). Estado inicial 0; estado final 1 = la baya
envenena, 0 = alimenta. El organismo decide comer o saltar (saltar es
seguro, sin comida). Componer funciones no es conmutativo: el orden importa.
Protocolo de episodios: 60 semillas, 100 episodios por semilla, muerte al
llegar a 10 dolores acumulados; comidas y dolores cuentan hasta la muerte.
Exactitud de decisión: comer si y solo si el estado final es 0.

## Pieza: bloque looped escrito con punto fijo

Una posición por signo más una fuente en x=-1 con estado 0 conocido.
Residual d=9: [const, x, x^2, a, b, p, k, sp, sk] (p estado compuesto
conocido, k conocido, sp/sk copia del vecino izquierdo). Una cabeza de
atención busca el vecino izquierdo con score -100*x_j^2 + 200*x_i*x_j
- 200*x_j (softmax concentra en x_j = x_i-1) y copia su (p,k) a (sp,sk).
MLP de 6 unidades tau(z)=ReLU(z)-ReLU(z-1) escritas analíticamente:
delta_p = tau(a+sk-k-1) + tau(b+sp+sk-k-2) - 2*tau(a+b+sp+sk-k-3),
delta_k = tau(sk-k), limpieza delta_sp=-tau(sp), delta_sk=-tau(sk).
Cada bucle propaga el estado un signo; con todo conocido, bucles extra no
cambian nada: punto fijo exacto. Pesos escritos a mano desde la ley, no
aprendidos: límite declarado, como en Looped WSP el algoritmo se conoce.

Comprobado en pequeño L=8 exhaustivo (4^8=65536 senderos); retenido OOD de
tamaño L=16/32/64/128/256 con senderos aleatorios por semilla fija
(2000 por tamaño, 1000 en 256). Atención completa hasta L=64; en 128/256
gather del vecino tras verificar atención completa contra gather, con
spot-check de atención completa en 20 senderos por tamaño grande.

## Brazos de comparación

- looped: la pieza.
- constante: control constante, comer siempre.
- revuelto: control revuelto/shuffled, signos permutados al azar antes del
  bloque (mismo multiconjunto, orden destruido).
- ablación cabeza: pieza apagada en la atención (sin copia del vecino).
- ablación MLP: pieza apagada en la actualización (delta=0).
- base sufijo: forma reducida fiel del organismo/store actual, celdas de
  cuota por sufijo de los últimos m signos sentidos, cuota aprendida de la
  experiencia exhaustiva en L=8, empate = comer (hambre). m es el mayor con
  4^m celdas a 2 bytes que cabe en el presupuesto de bytes del looped.
- base tabla: store exacto de senderos vistos en L=8 que quepan en el
  presupuesto, sin acierto = comer.

Presupuesto de bytes a igual presupuesto que viajan: looped viaja como
pesos no nulos dispersos a 4 bytes por no nulo (índice+valor) más cabecera
de 16 bytes; se cuentan también bytes materializados densos float64 y el
estado materializado por episodio. Las bases viajan con igual presupuesto
o menor, nunca mayor. Bytes contados antes de medir en el script.

## Puerta (gate) declarada antes de medir

POSITIVO solo si todo cruza a la vez, umbral numérico por cláusula:

1. L=8 exhaustivo: exactitud = 100 %.
2. Cada tamaño retenido OOD L=16/32/64/128/256: exactitud ≥ 0.99.
3. Supervivencia en L=32 y L=128: supervivencia ≥ 90 %, comidas ≥ 60,
   dolores ≤ 10 (métrica secundaria: dolores ≤ 10 por semilla de media).
4. Punto fijo: diferencia de estado con 2x y 4x bucles ≤ 1e-12.
5. Atención completa contra gather: diferencia ≤ 1e-20.
6. Controles constante/revuelto/ablación cabeza/ablación MLP: semillas
   resueltas (supervivencia, comidas ≥ 60 y dolores ≤ 10 a la vez en
   L=128) ≤ 10 % y exactitud ≤ 0.85 en cada tamaño retenido.
7. Bases a igual bytes: semillas resueltas ≤ 10 % en L=128 y el looped
   supera en comidas a la mejor base por ≥ 20 en L=128.
8. Bytes que viajan del looped ≤ 156 y bases ≤ bytes del looped.

PARCIAL si el looped cruza 1-5 pero falla 6 o 7 (compone, pero el control
o la base no atribuyen). NEGATIVO si el looped falla exactitud,
supervivencia o punto fijo. Parada: tamaños, semillas y umbrales fijados
aquí; si no cruza, no se ajusta tras medir sin declararlo como incidente
con causa; veredicto POSITIVO/PARCIAL/NEGATIVO honesto bajo esta puerta.

Riesgos declarados: la ley se conoce de antemano y se escribe, no se
descubre ni se aprende (regla sin trampas de la semilla: esto prueba la
pieza de composición, no el aprendizaje); signos-función más artificiales
que bayas clase×lado×olor; la base sufijo es forma reducida, no el
organismo del repo ocupado por la ronda 187; codificación dispersa de
4 bytes por no nulo es una convención declarada; x^2 crece con L y el
score con 100*L^2 (float64, límite de escala declarado); coste de bucles
O(L) secuencial y atención completa O(L^2) si no se usa gather.

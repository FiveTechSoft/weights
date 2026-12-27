# Lateral forma compilada con desconfianza en la semilla (2026-12-27): NEGATIVO

Orden de Antonio: «Lanza agentes que exploren posibles soluciones»,
pieza 3 de 3 en paralelo. Fuera de la cadena, ronda 187 intacta, sin
commit ni push, repo sin tocar (solo lectura). Puerta declarada en
`PLAN.md` antes de medir, validada con el MCP real por stdio,
`validate_plan kind='lateral'` 17/17, y revalidada 17/17 tras la
enmienda pre-puerta de la acción (`mcp_validate.json`); propuesta en
`MCP-PROPUESTA.md`. Evidencia: `experiment.py`, `results.json`,
`ckpt.json`, `run.log`. Reloj 701,8 s con Pool(4), dentro del
presupuesto declarado (<30 min).

Enmienda declarada antes de medir la puerta: el humo de cordura
semilla 999 fuera de puerta mostró que un bonus aditivo
+0,3 * share_forma duplica la señal de clase, satura el argmax y
derrota la sonda sin salida; la acción se enmendó a reescalar el
bonus existente por share_forma/share_clase capado a [-1,1], misma
escala y atenuaciones 184-186, sin tocar puerta, umbrales ni
parámetros. Lo medido abajo es la acción enmendada.

## Hipótesis probada

Escribir la forma de la ley como estructura del artefacto heredado:
los dos regímenes se relacionan por permutación de celdas
(lado x clase), forma escrita intercambiar clase con prior 0,97 en
familia declarada de 4 formas (identidad, clase, lado, ambas),
valores un solo conjunto elaborado viviendo con cuentas suaves por
posterior conjunta (forma, régimen), y el bonus de clase reescalado
por la señal que la forma deriva. Sin vetar, sin reescribir cuentas
de la base, sin atenuar como acción graduada: la forma debía aportar
el régimen contrario sin aprenderlo celda a celda, y la desconfianza
graduada corregir una forma errónea como en compilar-forma
(26,7 % obedecida, 91,8 % con desconfianza).

## Base reproducida cifra a cifra

Entrenamiento idéntico: muertes 0,017, comidas 672,03, dolores
35,38, bytes 3021,4 media / 3024 máx. Pieza apagada reproduce la base
186 cifra a cifra 60/60 en bayas y deriva larga. Candidato máx
3038 B (base + 14 B de capa: forma, valores, posteriores).

## Resultados (60 semillas, supervivencia % / comidas / dolores)

| brazo, deriva larga | heredero | fresh |
|---|---|---|
| base 186 | 80,0 / 68,23 / 9,92 | 88,3 / 75,63 / 10,25 |
| **candidato forma+desconfianza** | **46,7 / 45,38 / 22,43** | **13,3 / 22,05 / 19,77** |
| constante (congelada al nacer) | 13,3 / 14,77 / 17,25 | — |
| barajado (celda permutada) | 0,0 / 3,38 / 4,47 | — |
| forma errónea sin desconfianza | 6,7 / 11,80 / 17,27 | — |
| forma errónea con desconfianza | 10,0 / 25,10 / 21,05 | — |

No-regresión: bayas heredero 98,3 / 115,58 / 2,22 frente a base
100,0 / 119,50 / 0,52; deriva vieja heredero 43,3 / 45,38 / 22,05
frente a 88,3 / 74,15 / 8,00; nivel 5 idéntico en la práctica
(91,13 comidas frente a 91,08, dolores 1,37 frente a 1,40), donde
la clase no manda la forma casi no entra. Dosis: |share_forma| medio
0,572 en deriva larga heredero, signo contrario al share de clase en
179,7 pasos por vida; posterior final de la forma escrita 0,865 y
del régimen contrario 0,483. En fresh la forma escrita acaba en
0,964: la forma se identifica, lo que falla es actuar con ella.

## Puerta literal: NEGATIVO (3/7 cláusulas)

Cláusula cuello invertida con fuerza en ambos brazos: dolores
9,92 -> 22,43 heredero (pedía <= 8,92) y 10,25 -> 19,77 fresh
(pedía <= 9,25); supervivencia 80,0 -> 46,7 y 88,3 -> 13,3;
comidas -22,85 y -53,58. Ni PARCIAL. Pasan nivel 5, bytes y
controles (pieza apagada exacta 60/60; constante y barajado no
cruzan). Desconfianza también falla su cláusula: forma errónea con
desconfianza sube supervivencia solo +3,3 puntos sobre sin
desconfianza (10,0 frente a 6,7, pedía +10) y paga más dolores
(21,05 frente a 17,27, pedía -1,0), aunque su posterior sí abandona
la forma escrita (0,414 al final): corregir la forma no rescata si
actuar con la posterior ya envenenó los valores.

## Dónde se perdió

Bucle autoconfirmante, medido en la dosis: la posterior de régimen
puede cruzar a contrario por pocos desenlaces contradictorios
(valores heredados extremos, verosimilitud afilada), el bonus
reescalado cambia de signo en ~180 pasos por vida, el organismo
come/duele contra la ley vigente, y esos desenlaces actualizan los
valores en las celdas permutadas por la forma, contaminando el único
conjunto de valores que debía elaborarse limpio. Elaboración y
acción comparten la misma posterior: el error de régimen escribe los
valores que luego confirman el error. Es la cuarta acción sobre la
información de régimen que falla en la semilla, y la peor: vetar
cobraba supervivencia, escribir cuentas cobraba dolores, graduar
cobraba ambas, y derivar el bonus de la forma cobra todo, porque
revierte la señal en vez de atenuarla. La forma escrita en el
artefacto no basta; en el mundo de alias compilar la forma pagaba
porque los valores se inferían de ecuaciones sin actuar sobre el
mundo que las generaba. Aquí actuar cambia la vida que elabora.

## Límites honestos

Subconjunto de la puerta (bayas, deriva vieja/larga, nivel 5, bytes),
capa fuera del entrenamiento, una familia de 4 formas con la
verdadera dentro, un peso y una acción (reescalado) sin ajustar tras
ver la puerta. No prueba que toda forma en el artefacto falle;
prueba que esta, actuando con la misma posterior que elabora los
valores, envenena.

## Siguiente pieza propuesta (sin encolar, la cadena elige)

Separar elaboración de acción: valores congelados desde la herencia
(solo se mueve la posterior) o posterior que actúa solo sobre qué
viaja en los bytes del heredero, no sobre la decisión en vida; cada
una con la misma puerta cuello. Nada encolado.

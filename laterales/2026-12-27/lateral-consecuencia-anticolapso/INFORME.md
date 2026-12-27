# Lateral consecuencia anti-colapso — informe (2026-12-27)

Orden de Antonio: «Usa agentes y pruebAlo todo». Idea de Roll-JEPA
(arXiv:2612.37438, cifras de autores sin replicar): la consecuencia
contrarresta el colapso sin regularizador explícito. Puerta declarada
antes de medir en PLAN.md, validada con MCP real por stdio 17/17
(mcp_validate.json). Fuera de cadena, ronda 187 intacta, sin commit
ni push, nada encolado. Mundo heredado: 48 símbolos, Z12 oculto,
1200 experiencias ruido 5%, retenido OOD 576 parejas, 20 semillas,
misma vida e inicialización por brazo. Artefacto neuronal 1180 B
(E int8 + sonda int8 + cabecera), igual en los cuatro brazos.

## Veredicto: NEGATIVO en la puerta literal (3/7 cláusulas)

| brazo | sonda OOD | códigos ef. | rango ef. | NN mismo valor | cabeza propia |
|---|---|---|---|---|---|
| consecuencia sin regularizador | 5,8% | 47,7 | 15,1 | 95,3% | 57,4% |
| consecuencia+regularizador | 5,9% | 48,0 | 16,0 | 56,8% | 36,8% |
| latente sin ninguno | 7,8% | 1,0 | 1,3 | 6,4% | — |
| regularizador solo | 5,4% | 32,7 | 13,0 | 7,1% | — |
| revuelto | 4,8% | 48,0 | 15,7 | 5,8% | — |
| tabla / constante / pieza apagada | 7,7% | — | — | — | — |

Puerta: 1) consecuencia ≥90% sonda: NO (5,8%). 2) códigos ≥10: sí
(47,7). 3) consecuencia ≥ latente+20 pp: NO (−1,9 pp en sonda).
4) consecuencia a ≤5 pp de con-regularizador: sí. 5) latente
colapsa códigos ≤5: sí (1,0 en 20/20 semillas, coseno medio
≈1,0000, std por dimensión 0,00003). 6) bytes ≤4096 sí (1180),
dolores ≤10: NO (94,2/100 en sonda). 7) controles: sí (constante
7,7%, revuelto 4,8%, pieza apagada = tabla cifra a cifra 20/20).
PARCIAL pedía ≥70%: no. NEGATIVO, puerta sin mover.

## Lectura honesta: el mecanismo sí, mi sonda no

La consecuencia sí impidió el colapso y creó símbolo: sin
regularizador, el vecino más cercano de cada símbolo comparte su
valor oculto el 95,3% de las veces (diagnóstico post-hoc), frente a
6,4% del latente colapsado y 7,1% del regularizador solo. Es decir:
regularizador solo compra diversidad sin significado (32,7 códigos,
rango 13,0, NN 7,1%); consecuencia compra significado sin
regularizador. Y añadir el regularizador a la consecuencia dañó:
NN 95,3%→56,8% y cabeza propia 57,4%→36,8%. Eso apoya la idea de
Roll-JEPA y la lección de Beyond Collapse: el proxy geométrico no
certifica, y aquí estorba.

Pero la puerta falló por dos razones que no se maquillan:
1. Error de diseño declarado: la sonda lineal sobre concat(E[x],E[y])
   no puede componer una suma módulo; por eso todas las sondas caen
   a ~5-8% aunque la representación de consecuencia sea buena. La
   métrica principal declarada era inadecuada para esta ley.
2. Aun con la cabeza MLP propia, consecuencia solo llega a 57,4%
   OOD a esta vida (1200) y entrenamiento (500 épocas): lejos del
   90% y del símbolo duro de ayer (99,8%/113 B). La elaboración
   neuronal por gradiente aquí es peor que agrupar por
   intercambiabilidad; no se ajustó nada tras verlo (parada).

Matiz de códigos: 47,7 códigos efectivos no son 12 símbolos; cada
símbolo conserva vector propio y los alias se agrupan por cercanía
(NN 95,3%), no por identidad de código. No colapsar ≠ comprimir.

## Límites y siguiente pieza (sin encolar)

Consecuencia supervisada (clase observada), más fuerte que la acción
de Roll-JEPA; alias exactos; no replica LIBERO. Siguiente pieza con
puerta: misma comparación con sonda MLP (o tabla código×código tras
agrupar por NN) igual para todos los brazos, declarando la sonda
capaz de componer antes de medir; puerta ≥90% OOD y NN ≥90% sin
regularizador, y que el regularizador no mejore >5 pp. Si la sonda
capaz tampoco cruza, la consecuencia neuronal no basta a esta vida.

Evidencia: PLAN.md, experiment.py, results.json, mcp_validate.json,
MCP-PROPUESTA.md en este scratch. CPU 1109 s con contención de
laterales en paralelo (declarado; no es cifra del método).

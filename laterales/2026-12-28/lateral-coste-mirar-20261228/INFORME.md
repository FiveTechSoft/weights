# Lateral coste de mirar (2026-12-28)

Antonio 14:09 CET: siguiente, retorno y corrección, todo
con nuestro MCP. Último positivo main 1910455 (alarma +
corrección, 384 miradas sin cobrar). Aquí cada mirada
cuesta una experiencia, igual que una etiqueta. Barrido
N = 0..384 miradas por chequeo, misma política y biblioteca
de 58, 2000 ensayos por escenario y N. Puerta en PLAN.md
validada MCP validate_plan 17/17 antes de medir
(server_info y round_status solo lectura). Fuera de cadena,
ronda 187 intacta, nada encolado, sin commit/push.
Determinismo exacto al repetir el mínimo.

Símil fácil: el vigilante de la sombra cobra por mirar.
Resulta que las 6 preguntas de rutina ya descubren casi
todo: la sombra solo ayuda un poco con el producto, y
mirar 384 veces para ahorrar menos de 1 etiqueta no paga.

## Curva medida

| miradas N | OOD mezcla | etiquetas | coste total | falsa alarma | alarma producto | OOD producto | alarma xor |
|---|---|---|---|---|---|---|---|
| 0 | 99,37% | 56,48 | 56,48 | 0,00% | 0,0% | 96,32% | 0,0% |
| 6 | 99,39% | 56,44 | 62,44 | 1,05% | 5,5% | 97,04% | 1,2% |
| 12 | 99,41% | 56,54 | 68,54 | 0,95% | 14,0% | 97,54% | 1,2% |
| 24 | 99,43% | 56,50 | 80,50 | 1,15% | 44,8% | 98,48% | 3,1% |
| 48 | 99,55% | 56,93 | 104,93 | 1,30% | 85,8% | 99,67% | 8,5% |
| 96 | 99,54% | 57,02 | 153,02 | 1,05% | 99,7% | 100,0% | 21,6% |
| 192 | 99,53% | 56,50 | 248,50 | 1,15% | 100,0% | 100,0% | 58,1% |
| 384 | 99,54% | 56,19 | 440,19 | 0,75% | 100,0% | 100,0% | 95,4% |

## Veredicto: POSITIVO 4/4, con lectura honesta

N mínimo según la regla declarada: **0 miradas**. Sin
mirar nada, solo sonda de 6 y escalada, mezcla OOD 99,37%,
cada deriva >= 93,43% (umbral, el punto débil de siempre),
56,48 etiquetas = coste total, falsa alarma 0%, rechazo
5/5, 1240 B. Cumple las cuatro cláusulas; N=6..48 también.

Lo que esto dice de verdad: a coste igual por mirada y
etiqueta, la silueta no paga en este mundo. Mirar 384
ahorra solo 0,29 etiquetas de mezcla frente a no mirar
(56,19 vs 56,48) y compra +0,17 puntos OOD, casi todo en
producto (96,32% -> 100%). La silueta solo compensa si
mirar es casi gratis (menos de ~0,001 etiquetas por
mirada), si la sonda emparejada no puede hacerse en cada
chequeo, o si detectar pronto vale más que corregir al
chequear. Con vida escasa y sonda disponible, la política
buena es no mirar y preguntar 6.

Matiz por escenario: sin alarma, producto escala por sonda
en 94,9% de ensayos y a veces la sonda encaja con un
coeficiente y no escala (OOD 96,32%); con 48 miradas la
alarma de producto sube a 85,8% y su OOD a 99,67%. Si el
producto fuera frecuente o caro de fallar, 24-48 miradas
serían el compromiso; en la mezcla declarada 70/5 no pagan.

## Límites

Coste mirada=etiqueta es convención declarada; en la
semilla mirar puede ser casi gratis (observar) y etiquetar
caro (actuar/doler), o al revés. A,B uniformes, biblioteca
por construcción, mezcla 70/5, supervivencia derivada.
MCP: validate_plan 17/17 no detectó que el mínimo podía
ser trivialmente 0; propuesta en MCP-PROPUESTA.md.

## Siguiente pieza sin encolar

Chequeo sin sonda en cada paso: mirar barato entre sondas
raras (p. ej. sonda cada 10 chequeos, silueta 48 en los
demás) para ver si ahí la sombra sí paga; o coste asimétrico
mirada/etiqueta en la semilla larga. Lo elige la cadena.

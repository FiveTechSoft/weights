# Lateral compilar la forma, no el diccionario (2026-12-26): POSITIVO en la puerta literal

Orden de Antonio 2026-12-26: «Ok, adelante con las tres». Fuera de la
cadena, ronda 187 intacta, sin commit ni push, repo sin tocar. Puerta en
PLAN.md antes de medir, MCP real validate_plan kind='lateral' 17/17 por
stdio (mcp_validate.json). Evidencia: experiment.py, results.json.
CPU 244 s.

## Mundo y diseño
Mismo mundo y misma generación de vida que especificación parcial:
48 símbolos, valor oculto Z12, 4 alias/valor, clase (v(x)+v(y)) mod 12,
held-out OOD 576 parejas nunca vividas, ruido vida 5%, 20 semillas,
misma vida por brazo. Lo escrito candidato = la forma: operación de
composición y módulo, sin ningún valor. Residuo elaborado viviendo:
valor en Z12 por símbolo desde las ecuaciones vividas (propagación +
mejora coordenada, arranques declarados, selección solo por acuerdo con
la vida). Contraste directo: candidato diccionario (códigos de 24
escritos + tabla elaborada) y elaborar todo, que reproducen las cifras
de la lateral anterior (99,9% y 99,8% a 1200).

## Curva held-out (media 20 semillas)
| experiencias | elaborar todo | **forma** | diccionario | forma error sin desconf. | forma error con desconf. |
|---|---|---|---|---|---|
| 50 | 8,3% | 31,6% | 8,7% | 8,2% | 31,3% |
| 100 | 7,8% | 45,6% | 9,6% | 8,5% | 45,3% |
| 200 | 8,2% | **94,1%** | 12,0% | 11,2% | 86,2% |
| 400 | 15,3% | 92,0% | 19,6% | 16,4% | 97,6% |
| 800 | 88,4% | 97,3% | 88,6% | 23,4% | 97,9% |
| 1200 | 99,8% | 94,4% | 99,9% | 26,7% | 91,8% |

Bytes honestos con lo escrito: forma 42 B (16 cabecera + 2 forma +
24 valores), con desconfianza 43 B, elaborar todo 113 B, diccionario
130 B, compilar todo 42 B, tabla 1740 B. Compilar todo 100% con
0 experiencias. Controles a 1200: constante 7,7%, revuelto 8,2%,
forma alterada (coeficiente 6, colapsa el segundo valor) 11,8%;
pieza apagada = tabla cifra a cifra en todos los checkpoints.

## Puerta literal: POSITIVO (10/10)
Cruza 90% a 200 experiencias (<=400), supera a elaborar todo en
85,9 puntos ahí (>=30), experiencias hasta 90% = 1/6 de elaborar todo
(<=1/3), bytes 42 <= 113, dolores 5,9 <= 10 en el cruce, robustez con
desconfianza 91,8% >= 85% a 1200, desconfianza supera a obedecer la
forma errónea en 65,1 puntos (>=30), controles bajo umbral, pieza
apagada exacta, ancla 100%.

## Qué se aprende (mecanismo medido)
- Compilar la forma SÍ ahorra vida y bytes, al contrario que compilar
  el diccionario: el cuello era la tabla de composición (144 celdas);
  escrita la operación, el residuo son 48 valores y cada experiencia
  es una ecuación que los constriñe todos a la vez. Cruce a 200
  experiencias frente a 1200, con 42 B frente a 113/130 B.
- La desconfianza graduada evita el envenenamiento: forma errónea
  obedecida a ciegas se queda en 26,7%; permitiendo dudar con penalidad
  declarada 0,01 y familia declarada de 7 formas, la vida corrige la
  forma escrita y llega a 91,8% a 1200 (97,6% ya a 400).
- Límite medido dentro del positivo: la inferencia de valores cae en
  óptimos locales en algunas semillas — media no monótona (94,1% a 200,
  94,4% a 1200) y mínimo por semilla 43,8% a 1200, mientras elaborar
  todo y diccionario llegan a 99,8/99,9% a 1200. La forma escrita
  compra vida y bytes; la inferencia del residuo aún no es tan fiable
  como agrupar intercambiables cuando la vida sobra. Inferencia más
  fuerte (recocido/reinicios, como en anotar la duda) es el arreglo
  natural, no medido aquí.

## Límites y siguiente pieza (sin encolar)
La forma escrita aquí es la ley de composición exacta de un mundo de un
nivel con alias exactos; en lenguaje lo realista de saber es forma
parcial (sintaxis, composición) con excepciones, no la operación
completa, y la familia de desconfianza contenía la forma verdadera con
penalidad pequeña. No demuestra lenguaje ni escala ni ganancia en la
cadena. Siguiente pieza propuesta: forma parcial con excepciones
(operación escrita que vale para la mayoría y residuo que aprende
cuándo no vale), inferencia de valores más fuerte para cerrar el
mínimo por semilla, y llevar forma+residuo al mundo de la semilla con
la puerta entera como no-regresión.

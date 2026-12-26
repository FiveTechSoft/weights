# Lateral escalera nivel 2 (2026-12-26): POSITIVO en la puerta literal

Orden de Antonio: «Pues sigue, no te detengas, lanza agentes, pero yo creo
que estamos cerca y creo que ya casi tenemos todos los ingredientes para
conseguirlo». Pieza: la escalera, códigos de códigos. Fuera de la cadena,
ronda 187 intacta, sin commit ni push, repo sin tocar. Puerta declarada en
`PLAN.md` antes de medir y validada con el MCP real por stdio,
`validate_plan kind='lateral'` **17/17** (`mcp_validate.json`). Evidencia:
`experiment.py`, `results.json`. CPU 2,7 s. Sin incidentes.

## Mundo

48 símbolos, valor oculto Z12 (4 alias exactos). Leyes no dadas: nivel 1
pareja (x,y) -> a=(v(x)+v(y)) mod 12; nivel 2 pareja de parejas
((x,y),(u,w)) -> (a+2b) mod 12. Vida única en dos fases, misma corriente
para todos los brazos: 1200 experiencias de parejas (solo del 75% de
parejas) + 1200 de parejas de parejas (componentes solo de parejas de
entrenamiento), ruido 5% en ambas. Held-out nivel 2: 2000 cuádruplas
nunca vividas, componentes de las 2304 parejas (incluidas las 576 nunca
vividas en fase 1), evaluación limpia. Held-out nivel 1: 576 parejas
nunca vividas. 20 semillas. Azar 8,3%.

## Resultados (media 20 semillas, held-out nunca vivido)

| brazo | acc. nivel 2 | dolores/100 | bytes que viajan |
|---|---|---|---|
| A tabla concreta nivel 2 | 8,3% | 91,7 | 4215 |
| B un nivel plano (código^4) | 13,0% | 87,0 | 2957 |
| **C escalera dos niveles** | **99,8%** (mín 98,0%) | 0,24 | **185** |
| D estructura dada dos niveles | 99,9% (mín 98,8%) | 0,14 | 184 |
| E sin nivel 1 (ablación) | 18,3% | 81,7 | 1812 |
| constante / revuelto C | 8,3% / 8,3% | — | — |
| pieza apagada | = A cifra a cifra, 20/20 | — | = A |

No-regresión nivel 1: C 99,8% (mín 98,1%) en las 576 parejas nunca
vividas; D 99,9%. C descubrió 12 códigos en 19/20 semillas (13 en una)
sin que se le diera el número, igual que en nivel 1. Experiencias: 2400
todos los brazos.

## Puerta literal: POSITIVO, 6/6 cláusulas

C 99,8% >= 90%; supera a B en 86,8 puntos y a A en 91,5, ambos >= 30;
bytes C 185 <= 4096, <= A/4 (1054) y <= B/4 (739); dolores 0,24 <= 10;
nivel 1 C 99,8% >= 90%; constante 8,3%, revuelto 8,3%, pieza apagada = A,
D 99,9% >= 90%. Ningún umbral ajustado tras medir.

## Lectura: cada peldaño comprime y elabora

- Memorizar muere: A guarda 1200 cuádruplas (4215 B, ya sobre el
  presupuesto 4096) y en lo nunca vivido es constante (8,3%).
- Un solo nivel no basta: B tiene los códigos buenos de nivel 1 pero su
  tabla plana código^4 necesita ver cada combinación; 1167 entradas
  vividas (2957 B) y 13,0% en lo nuevo. El símbolo plano no compone.
- La escalera compone: C reduce cada pareja a su clase elaborada de
  nivel 1 y aprende clase x clase; 99,8% con 185 B, 23x menos que A y
  16x menos que B, prácticamente igualando a la estructura dada
  (99,9%, 184 B). El segundo peldaño no hizo falta recibirlo: se elaboró
  sobre lo elaborado, tirando la tabla concreta.
- Ablación sin nivel 1: E memoriza la tabla concreta de fase 1 (1812 B)
  y cae a 18,3% porque las componentes nunca vividas en fase 1 no tienen
  clase memorizada. El nivel 1 elaborado es lo que deja al nivel 2 ver
  parejas nuevas; sin él, la escalera no sube.

## Límites honestos

- Forma factorizada dada en ambos niveles (código-pareja y
  clase-de-pareja x clase-de-pareja) y sesgo de intercambiabilidad: el
  experimento mide elaboración y compresión dada esa forma, no descubrir
  la forma ni la ley. B plano es la definición declarada de un solo
  nivel-tabla; un aprendiz plano que descubriera aritmética sería otra
  pieza (y ya sería, en el fondo, elaborar el nivel 2).
- Alias exactos, como en nivel 1: la intercambiabilidad es observable
  sin ambigüedad. Con alias parciales el nivel 1 ya colapsaba si la
  ambigüedad era invisible; la escalera hereda ese límite y no se midió
  aquí con borrosidad.
- Dos peldaños no son la escalera del lenguaje
  (letra->sílaba->palabra->frase->intención): símbolos borrosos,
  dependientes de contexto y forma no factorizada quedan fuera. No
  demuestra lenguaje ni escala, ni que el organismo de la cadena gane
  con esta capa en deriva larga/herencia.

## Siguiente pieza propuesta (sin encolar, cadena elige)

Tercer peldaño con la misma puerta (parejas de parejas de parejas, ¿sigue
comprimiendo cada nivel o satura?) y/o escalera con alias parciales y
contexto observable (el régimen donde el nivel 1 degradaba con gracia:
¿el nivel 2 amplifica o amortigua el error del nivel 1?). Nada encolado.

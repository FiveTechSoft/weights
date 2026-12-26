# Lateral elaboración simbólica (2026-12-26): POSITIVO en la puerta literal

Orden de Antonio: «La elaboracion de lo observado hasta el pensamiento
simbolico seria aplicable a wsplang? Las capas del llm de lo concreto a
lo simbolico» — «Anota en el roadmap y lanzalo». Fuera de la cadena,
ronda 187 intacta, sin commit ni push, repo sin tocar (árbol ocupado:
nota de roadmap preparada en `ROADMAP-NOTA.md` de este scratch, no
aplicada). Puerta declarada en `PLAN.md` antes de medir y validada con
el MCP real por stdio, `validate_plan kind='lateral'` **17/17**
(`mcp_validate.json`). Evidencia: `experiment.py`, `results.json`.
CPU 2,3 s.

## Mundo

48 símbolos superficiales con valor oculto en Z12 (4 alias por valor,
asignación aleatoria por semilla, desconocida para el aprendiz).
Encuentro (x, y) -> clase (v(x)+v(y)) mod 12; la ley no se da. Vida:
1200 experiencias sobre el 75% de parejas, ruido de resultado 5%.
Held-out OOD: 576 parejas (25%) nunca vividas, evaluación limpia.
20 semillas, misma corriente de vida para todos los brazos. Azar 8,3%.

## Resultados (media 20 semillas, held-out nunca vivido)

| brazo | accuracy | comidas/100 | dolores/100 | bytes que viajan |
|---|---|---|---|---|
| A tabla (base) | 7,7% | 7,7 | 92,3 | 1740 |
| B2 relación (analogía, sin símbolo) | 70,1% | 70,1 | 29,9 | 1740 |
| **B3 símbolo aprendido** | **99,8%** (mín 98,1%) | 99,8 | 0,19 | **113** |
| constante | 7,7% | — | — | — |
| revuelto (B3, clases barajadas) | 7,7% | — | — | — |
| pieza apagada | = A cifra a cifra, 20/20 | — | — | = A |
| estructura dada (códigos verdaderos) | 99,9% | 99,9 | 0,10 | 112 |

B3 descubrió 12 códigos en 19/20 semillas (13 en una) sin que se le
diera el número: agrupó símbolos intercambiables en contexto vivido
(filas que coinciden >=70% en >=3 compañeros) y aprendió la tabla
código x código por mayoría, descartando la tabla concreta.

## Puerta literal: POSITIVO, 9/9 cláusulas

B3 99,8% >= 90%; supera a A en 92,1 puntos >= 30; bytes 113 <= 4096,
<= A y <= B2/4 (435); dolores 0,19 <= 10; constante 7,7% y revuelto
7,7% <= 25%; pieza apagada = A cifra a cifra; estructura dada 99,9%
>= 90%. Sin incidentes; ningún umbral ajustado tras medir.

## Qué aporta cada capa (ablación)

- Concreto (tabla): en held-out degenera a constante por construcción
  (la pareja nunca vivida no está; 7,7% = constante). Guardar lo
  observado tal cual no elabora nada.
- Relación (analogía por fila parecida, sin crear símbolo): 70,1%.
  Elabora, pero paga la tabla entera (1740 B) y falla cuando ningún
  alias vivió con ese compañero.
- Símbolo (código descubierto + tabla de códigos): 99,8% con 113 B,
  15x menos bytes que la tabla. Igualar prácticamente a la estructura
  dada (99,9%, 112 B) es el punto: aquí el símbolo no hizo falta
  recibirlo; se elaboró viviendo.

## Límites honestos

- Estructura dada de arquitectura, declarada: el sesgo genérico «lo
  intercambiable en contexto es lo mismo» y la forma factorizada
  código-pareja. No se dio la ley, ni Z12, ni el número de valores, ni
  los alias; pero el sesgo encaja exactamente con este mundo.
- Mundo con alias exactos: la intercambiabilidad es observable sin
  ambigüedad (filas idénticas salvo ruido). En lenguaje los símbolos
  no son alias exactos ni las filas coinciden; esto no demuestra
  lenguaje ni escala, ni que el organismo de la cadena (deriva larga,
  herencia) gane con esta capa: eso sería otra puerta en su mundo.
- La tabla A no se midió en parejas vividas (memorizaría); la pregunta
  era solo elaboración hacia lo nunca vivido.
- Experiencias: 1200 para todos; B3 no necesitó más vida que A, solo
  elaborar la misma. Coste de elaboración no cobrado en experiencias.

## Siguiente pieza propuesta (sin encolar, cadena elige)

Romper la exactitud del alias: símbolos con valor que depende del
contexto o alias parciales (coincidencia de fila 40-60%), y medir si
la elaboración degrada con gracia o colapsa; y/o llevar la capa de
códigos descubiertos al mundo de la semilla (kind-by-side / deriva)
con la puerta entera como no-regresión. Nada encolado.

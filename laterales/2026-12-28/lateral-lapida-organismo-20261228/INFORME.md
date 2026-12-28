# ¿Cuánta información obtendría el motor orgánico del dibujo? — NEGATIVO en la puerta declarada, extracción real pero hambrienta de vida (2026-12-28)

Lateral fuera de cadena, ronda 187 intacta, nada encolado, sin
commit/push. Puerta en PLAN.md validada con MCP `validate_plan`
kind=lateral 17/17 antes de medir; `round_status` consistente
(spec §9.151, ronda 187). Evidencia: `experiment.py`,
`resultados.json`, diagnóstico `experiment2.py`/`resultados2.json`.
El aprendiz solo vio tokens y contexto observable: sin coordenadas,
sin radios numéricos, sin ángulos, sin ley. 20 semillas.

## Mundo y resultados (vida declarada: 1200 experiencias, 72 marcas)

| brazo | OOD | dolores/100 | supervivencia | bytes |
|---|---|---|---|---|
| base tabla concreta | 8,1% | 91,9 | 0% | 2.801 |
| **candidato elaboración** | **42,4%** | 57,6 | 0% | 1.745 |
| sin contexto | 31,8% | 68,2 | 0% | — |
| constante / revuelto | 8,1% / 8,1% | — | — | — |
| estructura dada (techo) | 97,1% | 2,9 | 100% | — |
| pieza apagada | = base cifra a cifra | | | |

Sondas: **hueco sur 100%** retenido (base 2,5%): deduce orientación
y el puesto vacío entero. **Cadena de radios 64,0%** (base 35,0%),
19,2 códigos, pureza de nivel 87,6%: agrupa niveles a medias.
Códigos principales: 41,0 con **pureza angular 100%**: nunca fusiona
ángulos distintos; lo que le falta es fusionar alias que aún no ha
visto comportarse igual (perfiles escasos: ~17 encuentros por marca).

## Veredicto según puerta: NEGATIVO literal
42,4% <50%, códigos 41 fuera de 10–14, supervivencia 0%, sonda
radios 64% <90%. Solo cruzan hueco sur (100%), controles limpios y
techo 97,1%. Sin umbrales ajustados tras medir.

## Diagnóstico posterior (no cambia la puerta): era hambre, no ceguera
Misma pieza, más vida (diagnóstico declarado tras el veredicto):

| vida | candidato OOD | códigos | supervivencia | bytes |
|---|---|---|---|---|
| 1.200 | 42,4% | 41,0 | 0% | 1.745 |
| 4.800 | **100%** | **12,0 exactos** | 100% | 196 |
| 12.000 | 100% | 12,0 | 100% | 196 |

Con 4× vida extrae las doce posiciones exactas y compone en parejas
nunca vividas al 100%, viajando en 196 B frente a 2.801 de tabla.
La información está en el dibujo y la pieza la sabe leer; a igual
vida que mundo nuevo (48 símbolos, 93,9%) las 72 marcas diluyen los
perfiles y la fusión de alias queda a medias.

## Control defectuoso, declarado
El «mundo barajado» declarado (ángulo aleatorio por marca) dio
52,4%: no era control sin estructura, porque los valores aleatorios
se repiten (~6 marcas por valor) y conservan clases de
equivalencia que la elaboración extrae igual. Sustituido el control,
no el umbral: tabla aleatoria por pareja tipo W2 → candidato 8,3%,
71,6 códigos (casi cada marca sola). Sin estructura no inventa.

## Qué obtiene y qué no
- **Obtiene**: equivalencia de las doce posiciones (pura desde el
  principio, completa con vida suficiente), composición angular con
  contexto, orientación y hueco sur enteros, y agrupación parcial
  de niveles de radio.
- **No obtiene**: el valor numérico ÷√2 (sin coordenadas solo hay
  niveles ordenados, no la razón), la quiralidad (no estaba en los
  tokens), ni significado alguno: sefirot, letras como doctrina o
  Mesa de Salomón no están en las marcas y no aparecen.
- Sesgo declarado: intercambiable = alias angular encaja con este
  mundo como en mundo nuevo; se midió extraibilidad por la pieza,
  no semántica del dibujo. Supervivencia derivada, sin herencia.

Candidato sin encolar: fusión de alias con perfiles escasos
(acuerdo parcial ponderado o diario de encuentros compartidos) con
puerta a vida 1200 y 72 marcas: cruzar ≥90% sin más vida sería
mejora de la pieza, no del mundo. Mejora MCP: ninguna necesaria;
validate_plan lateral bastó, aunque no detectó el control
defectuoso — candidato a cláusula «control sin clases de
equivalencia» en validate_plan.

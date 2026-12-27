# Lateral subespacios anidados (2026-12-27): NEGATIVO en la puerta literal

Orden de Antonio: «Usa agentes y pruebAlo todo» (pieza 1 de 4,
revisión arXiv de hoy). Pieza: geometría de la jerarquía,
arXiv:2612.36231 —contención hijo⊂padre como subespacios
anidados— probada en nuestra escalera nivel 2. Fuera de la cadena,
ronda 187 intacta, sin commit ni push, repo sin tocar. Puerta
declarada en `PLAN.md` antes de medir y validada con el MCP real
por stdio, `validate_plan kind='lateral'` **17/17**
(`mcp_validate.json`). Evidencia: `experiment.py`, `results.json`.
CPU 636 s (la medida geométrica domina; propuesta MCP al respecto).

## Mundo y medida

Mismo mundo que escalera nivel 2: 48 símbolos, Z12 oculto, 4 alias
exactos, vida 1200+1200 ruido 5%, held-out OOD 2000 cuádruplas,
20 semillas. Representación primaria: estado interno elaborado
r=[código_x, código_y, código_u, código_w, a, b] one-hot en R72;
hijo=(a,b), padre=ĉ de la tabla nivel 2 elaborada; sonda de
20000 cuádruplas que solo mide. Contención centrada: top r=4 PCs
del hijo capturadas por top R=16 PCs del padre.

## Resultados (media 20 semillas)

| brazo | accuracy OOD | contención | energía capturada | centroide |
|---|---|---|---|---|
| **C escalera** | **99,76%** (mín 98,0%) | **0,443** (mín 0,426) | 0,290 | 0,841 |
| D estructura dada | 99,86% | 0,436 | 0,286 | 0,842 |
| plano (solo códigos) | — | 0,642 | 0,448 | 0,961 |
| padre barajado | — | 0,414 | 0,310 | 0,897 |
| subespacio aleatorio | — | 0,222 | 0,222 | 0,841 |
| revuelto (vida barajada) | 8,30% | 0,810 | — | — |
| constante / pieza apagada | 8,26% / =A 20/20 | 0 | 0 | 0 |
| embedding SVD (exploratorio) | — | 0,618 | 0,374 | 0,947 |
| embedding SVD, padre barajado | — | 0,588 | 0,406 | 0,949 |

Bytes que viajan C: 184,65 de media. Dolores C: 0,24/100.

## Puerta literal: NEGATIVO, 3/6 cláusulas

Pasan: accuracy/dolores (99,76% ≥90%, 0,24 ≤10), bytes, controles
(constante 8,26%, revuelto 8,30%, pieza apagada =A cifra a cifra
20/20). Fallan: contención C 0,443 <0,80; márgenes +0,029 sobre
padre barajado y +0,220 sobre aleatorio, ambos <0,30; contención
D 0,436 <0,80. Ni siquiera PARCIAL (pedía contención ≥0,60).
Ningún umbral ajustado tras medir.

## Lectura: colapso por equivalencia, no anidamiento

- La escalera acierta como ayer (99,76%) pero su variación de hijo
  no vive dentro del subespacio del padre: 0,443, apenas sobre el
  padre barajado (0,414). Ni la estructura dada anida (0,436):
  con ranuras one-hot escritas, la variación dentro de (a,b) es
  qué códigos concretos lo realizan, y esa variación es casi
  ortogonal a la variación entre hijos del mismo padre. El símbolo
  aquí colapsa por equivalencia —muchos concretos, un código—;
  no despliega un subespacio hijo dentro del padre.
- La medida, tal como la declaramos, además no discrimina lo
  aprendido: el revuelto, con accuracy de azar (8,30%), da
  contención 0,810, mayor que C; el plano sin ranuras a/b da
  0,642, también mayor; y el centroide del hijo se contiene más
  en el padre barajado (0,897) que en el verdadero (0,841). La
  contención de ranuras escritas certifica la construcción, no la
  jerarquía aprendida. Esto es un resultado sobre la medida en
  esta representación, no sobre el paper: en transformers
  entrenados la representación no viene en ranuras one-hot.
- El embedding SVD aprendido de la vida (exploratorio) sube a
  0,618, pero su padre barajado da 0,588: margen +0,031. Tampoco
  certifica anidamiento; la geometría aprendida aquí sigue siendo
  de clases que colapsan, no de subespacios que anidan.

## Límites honestos

- Representación primaria escrita por fórmula (ranuras one-hot):
  la geometría medida es la de esa forma dada, no emergente de
  entrenamiento como en el paper. D y plano acotan ese sesgo y
  ambos confirman el negativo, pero un bloque entrenado podría
  anidar donde el escrito no.
- Solo contención centrada; la subsunción (segunda medida del
  paper: la feature del padre dispara en el hijo) quedó fuera,
  declarada en el plan. En nuestro estado interno la subsunción
  es trivial por construcción (la ranura ĉ se escribe desde
  (a,b)), así que medirla aquí no informaría.
- Alias exactos y forma factorizada dada, como toda la escalera;
  dos peldaños no son la jerarquía del lenguaje.

## Siguiente pieza propuesta (sin encolar, cadena elige)

Subsunción y contención en representación aprendida sin ranuras:
embedding de símbolos elaborado solo de la vida con dimensión y
controles de geometría declarados, exigiendo margen ≥0,15 sobre
padre barajado antes de hablar de anidamiento; o contención en el
residual de un bloque entrenado pequeño (oráculo de entrenamiento
estándar) contra el bloque escrito, misma puerta. Nada encolado.

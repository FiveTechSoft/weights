# Lateral deriva de ley (2026-12-28): POSITIVO 4/4, re-elaborar solo el peldaño que deja de validar

Antonio el 2026-12-28 10:16 CET: "Siguiente ?" tras modelo
mayor POSITIVO y push 800b62a. Siguiente pieza de
generalización propuesta: deriva de ley, no solo nombres.
Sobre tres puertas + vectores offset, modelo mayor 96
símbolos / 4 contextos / nivel 3 (398 B que viajan). El
heredero afronta deriva de nombres 32 MAS deriva de ley en
una parte de la composición: principal, coeficiente nivel 2
2 -> 3; secundario, coeficiente nivel 3 2 -> 3. Candidato:
detectar de abajo arriba con sonda escasa por nivel (nivel 1
2400, niveles 2/3 900 cada uno, frente a 4800/nivel del
padre), re-elaborar solo la tabla que deja de validar
(<85% en validación), congelar el resto, rollback si la
re-elaborada no mejora en validación. Fuera de la cadena,
ronda 187 intacta, nada encolado, sin commit/push. Puerta
declarada antes en `PLAN.md`, validada MCP `validate_plan`
17/17 (`mcp_validate.json`; `server_info` y `round_status`
solo lectura: ronda 187 última, consistente). 10 semillas
por brazo, medias; retenido OOD nivel 1 parejas nunca vividas
x 4 contextos, niveles 2/3 2000 prompts nunca vividos por
semilla bajo ley y nombres del heredero. Evidencia
`experiment.py`/`results.json`; brazo principal repetido,
determinismo exacto salvo `cpu_seconds` (31,0 s total).

## Cifras exactas, principal (deriva coeficiente nivel 2)

- Candidato: nivel 1 100,0%, nivel 2 96,99%, nivel 3
  94,26% (mín. semilla 89,2%), dolores 5,7/100,
  supervivencia 100%, 398 B que viajan.
- Nada (solo re-etiquetar nombres, método de hoy): nivel 2
  8,38%, nivel 3 8,54%, supervivencia 0%. Ante deriva de
  ley, heredar nombres no basta: cae al azar (8,33%).
- Todo (re-elaborar fase, E, offsets y tablas desde la vida
  escasa del heredero): nivel 3 76,44%, supervivencia 70%.
  El grafo de fase solo alcanza 89,4% de símbolos con 1800
  experiencias nivel 1: re-elaborarlo todo paga la vida
  escasa otra vez. Congelar lo que valida gana 17,8 puntos.
- Barajado (entradas de la tabla re-elaborada permutadas):
  nivel 3 8,71%, azar. Constante 8,19%. Rechazo fuera de
  mundo 5/5, cero alucinación.
- Detección: validación nivel 2 antes de tocar nada 7,8%
  (la ley cambió, se ve); re-elaboró nivel 2 en 10/10
  semillas, nivel 3 en 0/10, peldaños re-elaborados media
  1,0. Tabla nivel 2 re-elaborada con 141,2/144 celdas
  vistas en 600 experiencias ruidosas: las celdas sin ver y
  el ruido explican el 96,99% en vez de 100%.
- Rollback ejercitado de verdad: tras arreglar el nivel 2,
  la validación nivel 3 quedó en 89,67% media y en 2/10
  semillas bajó de 85% (error del nivel 2 propagado), lo que
  disparó intento de re-elaborar el nivel 3; en ambas el
  rollback lo rechazó por no mejorar en validación y la
  tabla heredada quedó congelada. Sin rollback, esas dos
  semillas habrían tocado un peldaño sano.

Puerta: 1) 94,26/96,99/100 >= 85/85/90 ✓; 2) 94,26 >=
8,54+20, dolores 5,7 <= 15, supervivencia 100 >= 90 ✓;
3) barajado 8,71 <= 25, candidato >= todo-5, peldaños
1,0 <= 1,5, nivel 3 congelado 10/10 ✓; 4) 398 <= 1536,
constante 8,19 <= 25, rechazo 100% ✓. POSITIVO 4/4 sin
mover umbrales.

## Secundario (deriva coeficiente nivel 3)

Candidato: nivel 1 100,0%, nivel 2 100,0%, nivel 3 97,25%
(mín. 92,75%), supervivencia 100%. Nada: nivel 3 8,47%.
Todo: 78,32%. Barajado: 6,98%. Detección exacta en el otro
sentido: validación nivel 2 antes 95,63% (sano, no se toca,
0/10 re-elaborado), nivel 3 antes 8,73%, re-elaborado
10/10, sin rollbacks. La cláusula 3 de la puerta estaba
escrita para la deriva del nivel 2 (nivel 3 congelado), así
que en el secundario esa cláusula marca falso por diseño;
las demás cláusulas se cumplen con los mismos umbrales. La
detección acierta el peldaño en ambos sentidos.

## Transcripción exacta semilla 7 (principal, ley nueva)

- `((s88,s71,z=2),(s27,s40,z=0)) -> ?` → candidato
  `clase 6` ✓, nada `clase 2`
- `((s90,s43,z=1),(s45,s19,z=0)) -> ?` → `clase 8` ✓,
  nada `clase 2`
- `(((s9,s91,z=0),(s91,s58,z=1)),((s47,s92,z=2),(s81,s59,z=2))) -> ?`
  → `clase 8` ✓ nivel 3, nada `clase 2`
- `(((s85,s22,z=1),(s48,s16,z=2)),((s5,s77,z=3),(s93,s68,z=0))) -> ?`
  → `clase 3` ✓ (nada también acierta esta)
- `(((s14,s90,z=1),(s11,s25,z=0)),((s12,s29,z=1),(s81,s26,z=2))) -> ?`
  → `clase 5` ✓, nada `clase 6`
- Fuera de mundo 5/5 `RECHAZADO`, cero alucinación.

## Límites sin maquillar

Deriva de ley de un solo coeficiente entero en un peldaño,
en mundo hecho a la medida de la simetría circular: orden
circular de etiquetas, forma factorizada y rotación dadas,
composición por tablas no vectorial, alias exactos, tres
peldaños no son lenguaje, supervivencia derivada. La sonda
nivel 2/3 del heredero (900 por nivel) es vida nueva
declarada: sin ella la detección es ciega, y su coste es
parte del método, no gratis. Re-elaborar por mayoría deja
celdas sin ver: 94-97% tras deriva, no el 100% de la ley
intacta. No probado: deriva en el offset de contexto,
deriva simultánea en dos peldaños, deriva gradual, ley que
cambia de forma y no de coeficiente. Lo demostrado: el
artefacto detecta qué peldaño dejó de validar, re-elabora
solo ese con vida escasa, congela el resto con rollback que
protege peldaños sanos, y eso gana a no tocar nada (azar) y
a re-elaborarlo todo (76-78%) a igual vida y bytes.

## MCP: uso y fricción

Uso real: `validate_plan` kind='lateral' 17/17 antes de
medir, `server_info`, `round_status` (187 consistente).
Fricción ya conocida: el servidor exige el venv del
workspace; sin tocar el repo, mejora propuesta sigue siendo
lanzador que resuelva el venv o error que lo nombre.

## Veredicto y siguiente pieza sin encolar

POSITIVO 4/4 en el principal; secundario con detección
exacta en el otro peldaño y mismas cifras de nivel.
Siguiente pieza propuesta, sin encolar: deriva simultánea
en dos peldaños y deriva del offset de contexto (detectar
de abajo arriba cuando dos cosas fallan a la vez), o mundo
texto con deriva de vocabulario y de ley; semilla larga
solo si la cadena lo elige.

# Texto refrescado: re-elaborar solo el peldaño rancio (2026-12-28)

Antonio ordenó push y continúa; siguiente pieza propuesta tras
mundo texto NEGATIVO: herencia refrescada re-elaborando solo el
peldaño rancio en texto cronológico, con firma de segundo orden
y más vida de sonda. Lateral fuera de la cadena, ronda 187
intacta, nada encolado, sin commit ni push. Puerta declarada
antes en `PLAN.md`, validada con el MCP real por stdio
`validate_plan kind='lateral'` 17/17 antes de medir
(`mcp_validate.json`), más `server_info` y `round_status` de
solo lectura (ronda 187 consistente). Texto propio del proyecto
(WSP-LANG.md, 38.493 palabras), licencia declarada en el plan,
sin texto protegido ajeno.

## Veredicto en una frase

**NEGATIVO según la puerta declarada, sin maquillar.** El
refresco paga mucho frente a heredar congelado (candidato 1,195
frente a sin_refresco 1,408 y oráculo 1,374 bpb), pero la
detección declara rancios los cuatro peldaños en las 5 semillas:
en texto cronológico todo envejece a la vez, así que «refrescar
solo lo rancio» se convierte en re-elaborar todo con otro
nombre, y el candidato apenas gana a `todo` (1,200) y al
barajado refrescado (1,199), sin cruzar los márgenes exigidos.

Símil: en los mundos con ley se rompía un peldaño y los demás
aguantaban; en la casa del texto han cambiado los temas de
todas las habitaciones a la vez, y el heredero acaba
amueblándola entera con su sonda reciente.

## Qué se midió

Cortes cronológicos con más vida que el lateral anterior: padre
60% (23.095 palabras), sonda 15% (5.774), validación 5%
(1.925, detección de rancio, mezcla y rollback), retenido 20%
(7.699) intacto. Vocabulario 384 + UNK, deriva de 96 palabras
rangos 15..180, 5 semillas, misma medida bpb con OOV excluido y
P(UNK)/96 para ciego/constante. Firma de segundo orden:
0,5 identidad de vecinos ancla + 0,25 símbolos de vecinos +
0,25 media de vectores de vecinos, Hungarian y dos rondas de
refinamiento. Detección: peldaño rancio si su versión refrescada
desde la sonda traducida mejora su bpb de componente solo en
validación en >= 0,02; mezcla re-seleccionada en validación;
rollback a sin_refresco si no mejora en validación (no se
disparó). Bytes que viajan 9.306 + vocabulario 2.499 aparte,
mapa local 192 B.

## Cifras (medias 5 semillas, bpb retenido)

| brazo | bpb |
|---|---|
| **candidato refrescado** | **1,195** |
| barajado refrescado | 1,199 |
| todo (re-elaborar desde sonda) | 1,200 |
| oráculo congelado | 1,374 |
| sin_refresco (2ª orden, congelado) | 1,408 |
| ciego | 1,459 |
| constante | 1,499 |
| ablaciones sin_vectores / sin_copia / sin_simbolos | 1,224 / 1,383 / 1,222 |

Emparejamiento exacto 25,2% (inicial 21,7%): la firma de
segundo orden y la sonda 15% apenas mueven el 24,6% del lateral
anterior, aunque sin_refresco mejora de 1,414 a 1,408.
Peldaños rancios: 4,0 de 4 en candidato y barajado, 5/5
semillas. En validación, cada componente refrescado gana al
heredado: copia 1,08 frente a 1,51, símbolos 1,21 frente a
1,43, unigrama 1,31 frente a 1,46, vectores 1,40 frente a 1,44
(el margen menor, 0,028-0,044, aun así sobre el umbral 0,02).
Mezcla del candidato vec/copia/sim/uni = 0,2/0,6/0,2/0 en las
5 semillas. Rechazo fuera de mundo 5/5, dentro no rechaza.
Determinismo semilla 0 exacto. CPU ~7 s.

## Puerta cláusula a cláusula

1. Candidato <= todo-0,03, ciego-0,10 y oráculo-0,03: **no**
   (-0,005, -0,264 y -0,179 respectivamente).
2. Candidato <= sin_refresco-0,05 y <= barajado-0,03: **no**
   (-0,213 sí; -0,005 frente a barajado, no).
3. Bytes <= 10.240 y peldaños refrescados media <= 2,5: **no**
   (9.306 sí; 4,0 de 4, no).
4. Rechazo 100% y constante >= candidato+0,10: sí (+0,305).
Ni siquiera PARCIAL: exigía <= todo-0,01 y quedó en -0,005.

## Lectura y límites honestos

El diagnóstico es limpio: refrescar desde la sonda reciente
vale 0,21 bpb sobre heredar congelado, pero lo heredado no
paga casi nada una vez refrescado todo —el barajado refrescado
queda a 0,005, porque re-elaborar todos los peldaños desde la
sonda traducida es casi isomorfo a re-elaborar en el espacio de
superficies nuevas: el mapa correcto solo aporta la asignación
de símbolos congelada—. En deriva de ley la detección separaba
el peldaño roto del sano; en texto cronológico no hay peldaño
sano que congelar a esta escala de sonda: la herencia de
artefacto no compra nada que la sonda reciente no compre sola.
Límites: umbral de rancio 0,02 declarado (vectores lo cruza por
poco; con otro umbral sería otra puerta, no se mueve tras
medir), validación 5% para detectar/mezcla/rollback, deriva
detectable de superficies nuevas frecuentes, un solo texto
propio, artefacto de palabras.

Siguiente pieza sin encolar según dónde rompió: herencia que
pague en texto exige algo que la sonda escasa no pueda
re-elaborar sola —estructura de nivel superior congelada con
más vida del padre, o sonda del heredero mucho más escasa
donde heredar sí ahorre vida—; o deriva encubierta. Nada
encolado; la cadena elige.

Evidencia: `PLAN.md`, `experiment.py`, `results.json`,
`mcp_validate.py`, `mcp_validate.json` en este scratch.

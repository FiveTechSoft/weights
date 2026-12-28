# Lateral offset iterado (2026-12-28): POSITIVO 4/4, la iteración deshace la confusión nombres/offset

Antonio el 2026-12-28: "push y continua" tras deriva doble
POSITIVO 4/4 (preservada main a75d835) y offset secundario
NEGATIVO nivel 3 41,20%. Pieza ordenada: iterar
nombres<->offset de contexto con puerta propia, sobre modelo
mayor 96 símbolos / 4 contextos / nivel 3 (398 B).
Principal: delta = [0, 3, 3, 6] clases, el mismo que falló
en una pasada, más deriva de nombres 32. Secundario:
delta = [2, 5, 1, 4], ningún contexto intacto. Candidato:
ascenso por coordenadas offset->nombres hasta 6 rondas,
ronda aceptada solo si validación nivel 1 mejora (rollback
entero si no), parada techo 93%; luego peldaños de abajo
arriba con rollback. Fuera de cadena, ronda 187 intacta,
nada encolado, sin commit/push. Puerta declarada antes en
`PLAN.md`, validada MCP `validate_plan` 17/17
(`mcp_validate.json`; `server_info`/`round_status` solo
lectura, ronda 187 consistente). 10 semillas por brazo,
medias; retenido OOD nivel 1 parejas nunca vividas x 4
contextos, niveles 2/3 2000 prompts nunca vividos por
semilla bajo offset y nombres del heredero. Evidencia
`experiment.py`/`results.json`; brazo principal repetido,
determinismo exacto salvo `cpu_seconds` (49,8 s total).

## Cifras exactas, principal (delta = [0, 3, 3, 6])

- Candidato iterado: nivel 1 92,27%, nivel 2 92,66%, nivel 3
  92,50% (mín. semilla 25,0%), dolores 7,5/100,
  supervivencia 90%, 398 B que viajan. Validación nivel 1
  39,88% al inicio -> 88,07% tras iterar; rondas aceptadas
  media 1,2, rollbacks de iteración 0,1.
- Una pasada (método anterior, reproducido figura a figura):
  nivel 1 66,07%, nivel 2 51,10%, nivel 3 41,20%,
  supervivencia 0%. Iterar gana 51,3 puntos a una pasada a
  igual vida y bytes: la confusión nombres/offset era de
  orden, no de información.
- Sin rollback (ablación, 6 rondas fijas siempre aceptadas):
  nivel 3 90,82% (mín. 8,2%), supervivencia 90%. La guarda
  de validación paga poco en media (+1,7) pero levanta el
  peor caso de 8,2% a 25,0%: protege de rondas que empeoran,
  no desatasca óptimos locales.
- Todo (re-elaborar desde vida escasa): nivel 3 78,77%,
  supervivencia 70%. Barajado (offsets rotados un contexto):
  16,00%. Constante 8,77%. Azar 8,33%. Rechazo 5/5.
- Especificidad: peldaños nivel 2/3 re-elaborados media 0,1
  (nivel 2 en 1/10 semillas, nivel 3 en 0/10), rollbacks de
  peldaño 0,1: resuelto el offset, las tablas heredadas
  validan (87,90% / 89,23% antes) y casi nunca se tocan.
- La semilla mínima (25,0% nivel 3) es óptimo local
  nombres/offset mutuamente consistente pero falso: 9/10
  semillas sobreviven, 1 queda atrapada. La transcripción
  semilla 7 declarada antes cayó justo en una semilla mala
  (1/5 aciertos); no se cambia de semilla tras verlo.

Puerta: 1) 92,50/92,66/92,27 >= 85/85/90 ✓; 2) 92,50 >=
41,20+20, dolores 7,5 <= 15, supervivencia 90 >= 90 ✓;
3) barajado 16,00 <= 25, candidato >= todo-5, rondas 1,2 en
[1,6], peldaños 0,1 <= 1,0 ✓; 4) 398 <= 1536, constante
8,77 <= 25, rechazo 100% ✓. POSITIVO 4/4 sin mover umbrales,
con supervivencia justo en el umbral por la semilla atrapada.

## Secundario (delta = [2, 5, 1, 4]): PARCIAL, la guarda para pronto

Candidato: nivel 1 78,43%, nivel 2 73,71%, nivel 3 73,24%
(mín. 7,7%), supervivencia 70%; rondas aceptadas 1,8,
rollbacks de iteración 0,3, validación nivel 1 18,98% ->
74,68%. Una pasada: 8,31% nivel 3, azar. Todo: 80,32%.
Barajado 9,15%. Con los umbrales del principal no cruza la
cláusula 1: PARCIAL honesto (nivel 3 >= 70%, rechazo 100%,
barajado <= 25%). Diagnóstico medido por la ablación: sin
rollback llega a 81,72% nivel 3 y supervivencia 80%, mejor
que el candidato guardado: cuando ningún contexto está
intacto, una ronda puede no mejorar validación y aun así
ser el paso que desatasca la siguiente; la guarda que
protege en el principal aquí detiene la iteración pronto.
Siguiente pieza para esto: aceptar rondas con paciencia
(p. ej. 2 rondas sin mejora antes de rollback) o reinicios
con offsets rotados, con puerta propia; no ajustado aquí
tras verlo.

## Transcripción exacta semilla 7 (principal, offset nuevo)

Semilla declarada antes; resultó ser de las malas (óptimo
local), se reporta tal cual:
- `((s88,s71,z=2),(s27,s40,z=0)) -> ?` → candidato
  `clase 2`, una pasada `clase 2`, verdad `clase 5`
- `((s90,s43,z=1),(s45,s19,z=0)) -> ?` → `clase 8`,
  una pasada `clase 8`, verdad `clase 5`
- `(((s9,s91,z=0),(s91,s58,z=1)),((s47,s92,z=2),(s81,s59,z=2))) -> ?`
  → `clase 2` ✓ nivel 3, una pasada `clase 2`
- `(((s85,s22,z=1),(s48,s16,z=2)),((s5,s77,z=3),(s93,s68,z=0))) -> ?`
  → `clase 6`, una pasada `clase 6`, verdad `clase 0`
- `(((s14,s90,z=1),(s11,s25,z=0)),((s12,s29,z=1),(s81,s26,z=2))) -> ?`
  → `clase 9`, una pasada `clase 9`, verdad `clase 3`
- Fuera de mundo 5/5 `RECHAZADO`, cero alucinación.

## Límites sin maquillar

Offset por contexto y nombres en mundo hecho a la medida de
la simetría circular: orden circular, forma factorizada y
rotación dadas, composición por tablas no vectorial, alias
exactos, tres peldaños no son lenguaje, supervivencia
derivada y justo en umbral (90%). Sondas del heredero
declaradas: sin ellas la iteración es ciega. Óptimo local
nombres/offset atrapa ~1/10 semillas en el principal y más
en el secundario sin ancla; la guarda de rollback protege
del empeoramiento pero también detiene desatascos (81,72%
sin guarda frente a 73,24% con guarda en el secundario).
No probado: paciencia/reinicios en la iteración, deriva
gradual, ley que cambia de forma, mundo texto.

## MCP: uso y fricción

Uso real: `validate_plan` kind='lateral' 17/17 antes de
medir, `server_info`, `round_status` (187 consistente).
Fricción ya conocida: el servidor exige el venv del
workspace; sin tocar el repo, mejora propuesta sigue siendo
lanzador que resuelva el venv o error que lo nombre.

## Veredicto y siguiente pieza sin encolar

POSITIVO 4/4 en el offset que dio NEGATIVO 41,20% en una
pasada: iterar nombres<->offset con rollback sube a 92,50%
nivel 3 a igual vida y 398 B, peldaños sanos casi intactos.
PARCIAL en offset sin contexto ancla, donde la guarda para
pronto. Siguiente sin encolar: paciencia/reinicios en la
iteración con puerta propia, o mundo texto con deriva de
vocabulario y de ley; semilla larga solo si la cadena lo
elige.

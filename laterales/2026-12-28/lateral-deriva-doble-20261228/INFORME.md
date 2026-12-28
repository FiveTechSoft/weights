# Lateral deriva doble (2026-12-28): POSITIVO 4/4 en dos peldaños a la vez; offset NEGATIVO secundario

Antonio el 2026-12-28 10:55 CET: "push y continua" tras
deriva de ley POSITIVO 4/4. Siguiente pieza sin encolar:
deriva simultánea en dos peldaños / offset de contexto,
sobre modelo mayor 96 símbolos / 4 contextos / nivel 3
(398 B). Principal: coeficientes nivel 2 y 3 cambian 2 -> 3
a la vez, más deriva de nombres 32. Secundario: offset de
contexto delta = [0, 3, 3, 6] clases, coeficientes intactos.
Candidato: detectar de abajo arriba (offset, nivel 2, nivel
3) con sonda escasa por nivel (2400/900/900), re-elaborar
solo lo que deja de validar (<85%), congelar resto, rollback
si no mejora en validación. Fuera de cadena, ronda 187
intacta, nada encolado, sin commit/push. Puerta declarada
antes en `PLAN.md`, validada MCP `validate_plan` 17/17
(`mcp_validate.json`; `server_info`/`round_status` solo
lectura, ronda 187 consistente). 10 semillas por brazo,
medias; retenido OOD nivel 1 parejas nunca vividas x 4
contextos, niveles 2/3 2000 prompts nunca vividos por
semilla bajo ley y nombres del heredero. Evidencia
`experiment.py`/`results.json`; brazo principal repetido,
determinismo exacto salvo `cpu_seconds` (32,6 s total).

## Cifras exactas, principal (deriva doble nivel 2 + nivel 3)

- Candidato: nivel 1 100,0%, nivel 2 96,99%, nivel 3
  90,31% (mín. semilla 84,1%), dolores 9,7/100,
  supervivencia 100%, 398 B que viajan.
- Nada (solo re-etiquetar nombres): nivel 2 8,38%, nivel 3
  8,44%, supervivencia 0%. Azar 8,33%.
- Todo (re-elaborar fase, E, offsets y tablas desde vida
  escasa): nivel 3 77,20%, supervivencia 70%. Congelar lo
  que valida y re-elaborar solo los dos peldaños rotos gana
  13,1 puntos a re-elaborarlo todo a igual vida y bytes.
- Barajado (tabla nivel 2 re-elaborada permutada): nivel 3
  7,89%, azar. Constante 8,35%. Rechazo fuera de mundo 5/5.
- Detección exacta con dos fallos a la vez: validación nivel
  1 antes 95,22% (offset sano, re-elaborado 0/10), nivel 2
  antes 7,80%, tras arreglar nivel 2 validación nivel 3
  8,80%; re-elaboró nivel 2 en 10/10 y nivel 3 en 10/10,
  peldaños media 2,0, rollbacks 0. Tablas re-elaboradas con
  141,2/144 y 141,1/144 celdas vistas: celdas sin ver y
  ruido componiéndose en dos peldaños explican 90,31% frente
  a 94,26% con un solo peldaño derivado y 100% ley intacta.

Puerta: 1) 90,31/96,99/100 >= 85/85/90 ✓; 2) 90,31 >=
8,44+20, dolores 9,7 <= 15, supervivencia 100 >= 90 ✓;
3) barajado 7,89 <= 25, candidato >= todo-5, peldaños 2,0
<= 2,5, nivel 2 y 3 re-elaborados 10/10 ✓; 4) 398 <= 1536,
constante 8,35 <= 25, rechazo 100% ✓. POSITIVO 4/4 sin
mover umbrales.

## Secundario (deriva de offset): NEGATIVO, diagnóstico claro

Candidato: nivel 1 66,07%, nivel 2 51,10%, nivel 3 41,20%,
supervivencia 0%. Nada: nivel 3 25,25%. Todo: 78,77%.
Barajado: 13,82%. Detección: validación nivel 1 antes
39,88%, offset re-elaborado 9/10, pero no basta: el
re-etiquetado de nombres se hizo antes, bajo offset ya
derivado, y confundió deriva de nombres con deriva de
offset, dejando filas mal asignadas que la re-estimación de
offset no deshace. Rollbacks de peldaño media 2,0 por
semilla protegieron tablas sanas de intentos disparados por
el error propagado. La cláusula 3 de la puerta estaba
escrita para la deriva doble, no para este brazo; con los
mismos umbrales de nivel, el secundario no cruza: es
NEGATIVO honesto. Siguiente pieza para offset: detectar
offset antes de re-etiquetar o iterar nombres<->offset hasta
validar, con puerta propia; no ajustado aquí tras verlo.

## Transcripción exacta semilla 7 (principal, ley doble nueva)

- `((s88,s71,z=2),(s27,s40,z=0)) -> ?` → candidato
  `clase 6` ✓, nada `clase 2`
- `((s90,s43,z=1),(s45,s19,z=0)) -> ?` → `clase 8` ✓,
  nada `clase 2`
- `(((s9,s91,z=0),(s91,s58,z=1)),((s47,s92,z=2),(s81,s59,z=2))) -> ?`
  → `clase 0` ✓ nivel 3, nada `clase 2`
- `(((s85,s22,z=1),(s48,s16,z=2)),((s5,s77,z=3),(s93,s68,z=0))) -> ?`
  → `clase 8` ✓, nada `clase 3`
- `(((s14,s90,z=1),(s11,s25,z=0)),((s12,s29,z=1),(s81,s26,z=2))) -> ?`
  → `clase 2` ✓, nada `clase 6`
- Fuera de mundo 5/5 `RECHAZADO`, cero alucinación.

## Límites sin maquillar

Coeficientes enteros en dos peldaños y offset por contexto
en mundo hecho a la medida de la simetría circular: orden
circular, forma factorizada y rotación dadas, composición
por tablas no vectorial, alias exactos, tres peldaños no
son lenguaje, supervivencia derivada. Sondas del heredero
declaradas: sin ellas la detección es ciega. Error de
celdas sin ver se compone: 100% ley intacta, 94,26% un
peldaño, 90,31% dos peldaños. Offset simultáneo con nombres
rompe el orden actual de detección (nombres antes que
offset): 41,20% frente a 78,77% re-elaborando todo. No
probado: deriva gradual, ley que cambia de forma, offset
con iteración nombres<->offset, mundo texto.

## MCP: uso y fricción

Uso real: `validate_plan` kind='lateral' 17/17 antes de
medir, `server_info`, `round_status` (187 consistente).
Fricción ya conocida: el servidor exige el venv del
workspace; sin tocar el repo, mejora propuesta sigue siendo
lanzador que resuelva el venv o error que lo nombre.

## Veredicto y siguiente pieza sin encolar

POSITIVO 4/4 en deriva simultánea de dos peldaños con
detección exacta 10/10 en ambos y offset sano intacto;
NEGATIVO en offset secundario por confusión nombres/offset.
Siguiente sin encolar: iteración nombres<->offset con puerta
propia, o mundo texto con deriva de vocabulario y de ley;
semilla larga solo si la cadena lo elige.

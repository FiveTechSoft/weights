# Lateral offset paciencia/reinicios (2026-12-28): PARCIAL, reinicios rescatan la media, no el mínimo

Antonio el 2026-12-28: "push y continua" tras offset iterado
POSITIVO 4/4 principal (delta=[0,3,3,6], nivel 3 92,50%, mínimo
semilla 25,0%, 1/10 óptimo local) y PARCIAL secundario
(delta=[2,5,1,4], 73,24%, mínimo 7,7%). Pieza: paciencia 2
rondas sin mejora antes de revertir a la mejor foto + 4 reinicios
deterministas con offsets rotados por contexto, selección solo
por validación nivel 1, sobre modelo mayor 96 símbolos /
4 contextos / nivel 3 (398 B). Fuera de cadena, ronda 187
intacta, nada encolado, sin commit/push. Puerta declarada antes
en `PLAN.md`, validada MCP `validate_plan` 17/17
(`mcp_validate.json`; `server_info`/`round_status` solo lectura,
ronda 187 consistente). 10 semillas por brazo, medias y mínimos;
retenido OOD nivel 1 parejas nunca vividas x 4 contextos,
niveles 2/3 2000 prompts nunca vividos por semilla. Evidencia
`experiment.py`/`results.json`; brazo principal repetido,
determinismo exacto salvo `cpu_seconds` (168,1 s total).
`iterado_anterior` reproduce figura a figura el lateral previo
(92,50% / 73,24% nivel 3): la comparación es a igual vida,
sondas y bytes; paciencia/reinicios solo gastan cómputo local
(media 13,1 rondas totales principal, 15,1 secundario).

## Cifras exactas

Principal delta=[0,3,3,6], nivel 3 / mínimo / supervivencia:
- Candidato paciencia+reinicios: 90,69% (nivel 1 93,17%, nivel 2
  91,36%), mín. 6,95%, supervivencia 90%, dolores 9,3/100, 398 B.
  Validación nivel 1 elegida 89,18% media; reinicio elegido
  media r=0,1; pasos exploratorios 0,4.
- Iterado anterior y paciencia sola: idénticos, 92,50%, mín.
  25,0%, supervivencia 90%. En r=0 la paciencia no cambia nada:
  la trayectoria o mejora o queda atrapada sin paso exploratorio
  útil.
- Reinicios sola (guarda estricta): 91,50%, mín. 15,0%,
  supervivencia 90%.
- Sin rollback 90,82% mín. 8,2%; todo 78,77% mín. 54,05%;
  una pasada 41,20%; barajado 15,73%; constante 8,77%. Rechazo 5/5.

Secundario delta=[2,5,1,4], nivel 3 / mínimo / supervivencia:
- Candidato: 90,76% (nivel 1 93,31%, nivel 2 91,49%), mín.
  7,60%, supervivencia 90%, dolores 9,2/100, 398 B. Validación
  elegida 88,83%; reinicio elegido media r=0,2; exploratorios 0,5.
  Gana 17,5 puntos al iterado anterior (73,24%) y cruza de sobra
  el sin_rollback (81,72%): sin ancla, reiniciar sí desatasca.
- Paciencia sola: 81,55%, mín. 7,60%, supervivencia 80% — casi
  el sin_rollback: la paciencia en una trayectoria equivale a
  quitar la guarda, no a encontrar otra cuenca.
- Reinicios sola: 91,68%, mín. 16,85%, supervivencia 90%, mejor
  que el candidato en ambos brazos: añadir paciencia a los
  reinicios resta 0,8-0,9 puntos de media, no suma.
- Todo 80,32% mín. 63,70%; una pasada 8,31%; barajado 8,98%;
  constante 8,16%. Rechazo 5/5.

Especificidad: peldaños re-elaborados media 0,1 en ambos brazos
(nivel 3 en 1/10, nivel 2 en 0/10): resuelto nombres/offset, las
tablas heredadas validan y casi nunca se tocan, como antes.

Puerta: 1) principal medias 90,69/91,36/93,17 y supervivencia
90% cumplen, pero mínimo 6,95% < 50% ✗; 2) secundario medias
90,76/91,49/93,31 y supervivencia 90% cumplen, mínimo 7,60%
< 50% ✗; 3) paga y específico ✓ (secundario +17,5 sobre
iterado anterior, principal -1,8 dentro del -2 declarado,
candidato a <=2 de sus piezas, barajado <=25%, >= todo-5,
peldaños 0,1); 4) 398 B, constante <=25%, rechazo 100% ✓.
PARCIAL honesto 2/4 cláusulas: la media se rescata en ambos
brazos, el mínimo no — sigue habiendo ~1/10 semillas atrapada,
y en el principal el mínimo incluso empeora (25,0% -> 6,95%)
porque la selección por validación puede elegir una trayectoria
falsa que valida mejor que la atrapada honesta.

## Lectura

Los reinicios rotados pagan: otra cuenca nombres/offset existe y
la validación la reconoce en media (secundario 73,24% -> 91,68%
solo reinicios). La paciencia no paga: sola imita a sin_rollback
y sobre reinicios resta. El óptimo local no desaparece: en la
semilla mala todas las cuencas alcanzadas son falsas o la
validación de 600 elige la falsa; `todo` (re-elaborar desde vida
escasa) tiene peor media pero mínimo 54-64%, es decir, nunca se
atrapa del todo. Siguiente pieza sin encolar que esto sugiere:
selección/validación más fuerte entre reinicios (validar también
nivel 2, o sonda de validación mayor declarada) o mezcla
herencia/todo cuando ninguna trayectoria valida sobre un umbral,
con puerta propia; no ajustado aquí tras verlo.

## Transcripción exacta semilla 7 (principal)

Semilla declarada antes; era la mala del lateral anterior:
- `((s88,s71,z=2),(s27,s40,z=0)) -> ?` → candidato `clase 6`,
  una pasada `clase 2`, verdad `clase 5`
- `((s90,s43,z=1),(s45,s19,z=0)) -> ?` → `clase 5` ✓,
  una pasada `clase 8`, verdad `clase 5`
- `(((s9,s91,z=0),(s91,s58,z=1)),((s47,s92,z=2),(s81,s59,z=2))) -> ?`
  → `clase 1`, una pasada `clase 2`, verdad `clase 2`
- `(((s85,s22,z=1),(s48,s16,z=2)),((s5,s77,z=3),(s93,s68,z=0))) -> ?`
  → `clase 0` ✓, una pasada `clase 6`, verdad `clase 0`
- `(((s14,s90,z=1),(s11,s25,z=0)),((s12,s29,z=1),(s81,s26,z=2))) -> ?`
  → `clase 10`, una pasada `clase 9`, verdad `clase 3`
- Fuera de mundo 5/5 `RECHAZADO`, cero alucinación.

## Límites sin maquillar

Offset por contexto y nombres en mundo hecho a la medida de la
simetría circular: orden circular, forma factorizada y rotación
dadas, composición por tablas no vectorial, alias exactos, tres
peldaños no son lenguaje, supervivencia derivada y justo en
umbral (90% ambos brazos). Sondas del heredero declaradas: sin
ellas reiniciar es ciego. Selección entre 4 trayectorias por
validación de 600 puede sobreajustar esa sonda — el mínimo
principal empeorando es la firma. Cómputo local x~7 rondas
frente a iterado anterior a igual vida/bytes. No probado:
validación multinivel para seleccionar, deriva gradual, ley que
cambia de forma, mundo texto.

## MCP: uso y fricción

Uso real: `validate_plan` kind='lateral' 17/17 antes de medir
(tras declarar la métrica secundaria con umbral, que la primera
validación echó en falta: 16/17), `server_info`, `round_status`
(187 consistente). Fricción ya conocida: el servidor exige el
venv del workspace; sin tocar el repo, mejora propuesta sigue
siendo lanzador que resuelva el venv o error que lo nombre.

## Veredicto y siguiente pieza sin encolar

PARCIAL: reinicios rotados rescatan la media del brazo sin ancla
(73,24% -> 90,76% candidato, 91,68% reinicios sola) a igual vida
y 398 B, pero paciencia no aporta y el mínimo de semilla no se
rescata en ningún brazo (6,95% / 7,60% frente a puerta 50%).
Siguiente sin encolar: selección entre reinicios con validación
multinivel o repliegue a `todo` si ninguna trayectoria valida,
con puerta propia; o mundo texto con deriva de vocabulario y de
ley; semilla larga solo si la cadena lo elige.

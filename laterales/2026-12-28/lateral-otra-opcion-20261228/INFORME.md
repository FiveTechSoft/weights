# Lateral otra opción (2026-12-28): POSITIVO 4/4, nivel 4 y 5 sin sonda propia

Antonio el 2026-12-28 11:07 CET: "volvamos al ultimo paso
positivo y busquemos otra opcion". Último positivo claro:
offset iterado POSITIVO 4/4 nivel 3 92,50% (main be02d2f);
paciencia PARCIAL y mundo texto NEGATIVO no mandan. Otra
opción elegida: **más peldaños sin sonda propia**. El padre
elabora niveles 1-5 (96 símbolos / 4 contextos, vida 4800 por
nivel, tablas de composición 2-5 congeladas, 544 B que viajan,
471 B hasta nivel 4). El heredero deriva nombres 32 más offset
principal delta=[0,3,3,6], secundario [2,5,1,4], y solo recibe
sondas escasas de niveles 1-3 (2400/900/900): adapta
nombres<->offset iterando con rollback (método positivo) y
peldaños 2/3 de abajo arriba. **Nivel 4 y 5: cero experiencias
del heredero para el candidato**, tablas jamás tocadas ni
validadas con su vida. Fuera de cadena, ronda 187 intacta,
nada encolado, sin commit/push. Puerta declarada antes en
`PLAN.md`, validada MCP `validate_plan` 17/17
(`mcp_validate.json`; `server_info`/`round_status` solo
lectura). 10 semillas por brazo, medias; retenido OOD nivel 1
parejas nunca vividas x 4 contextos, niveles 2-5 2000 prompts
nunca vividos por semilla y nivel bajo nombres y offset del
heredero. Evidencia `experiment.py`/`results.json`; brazo
principal repetido, determinismo exacto salvo `cpu_seconds`
(82,6 s total).

## Cifras exactas, principal (delta = [0, 3, 3, 6])

- Candidato: nivel 1 100,0%, nivel 2 100,0%, nivel 3 100,0%,
  **nivel 4 100,0% (mín. semilla 100,0%) sin sonda nivel 4**,
  nivel 5 100,0% (secundaria declarada) sin sonda nivel 5;
  dolores 0,0/100 nivel 4, supervivencia 100%, 544 B que
  viajan. Validación nivel 1 43,33% al inicio -> 94,90% tras
  iterar; rondas aceptadas media 1,2; peldaños 2/3
  re-elaborados 0,0 (validaban 95,37% / 95,53% antes).
- Una pasada (método anterior al positivo): nivel 3 50,07%,
  nivel 4 44,94%, nivel 5 40,79%, supervivencia 0%. Iterar
  nombres<->offset abajo compra también los peldaños que el
  heredero nunca vivió: +55,1 puntos nivel 4.
- Todo con sonda 4 (re-elaborar desde vida escasa **más sonda
  nivel 4 de 600 asignar que el candidato no tiene**): nivel 1
  97,78%, nivel 3 80,14%, nivel 4 58,15%, supervivencia 30%,
  471 B. Heredar la escalera sin sonda gana por 41,9 puntos a
  re-elaborarla con sonda: el error de fase al re-elaborar se
  compone peldaño a peldaño; la tabla heredada, no.
- Ciego (herencia sin adaptar): nivel 4 8,44%, nivel 5 8,29%,
  azar. Barajado (offsets rotados un contexto): nivel 4
  13,22%, nivel 5 13,18%. Constante: nivel 4 8,31%. Azar
  8,33%. Rechazo fuera de mundo 5/5.
- Por qué 100,0% y no 92,50% como el positivo anterior: no es
  reproducción figura a figura. La vida del padre en niveles
  4/5 cambia el flujo RNG (deriva y sondas salen distintas) y
  en esta tirada ninguna semilla principal cayó en el óptimo
  local nombres/offset que atrapó 1/10 antes. Resueltos
  nombres y offset, las clases son discretas y las tablas
  densas (144/144 entradas en niveles 4 y 5): componer no
  degrada, no hay error analógico que se componga. El 100,0%
  dice "la escalera exacta viaja", no "siempre se resuelve
  nombres/offset".

Puerta: 1) nivel 4 100,0 >= 85 sin sonda, nivel 3 100,0 >= 85,
nivel 1 100,0 >= 90 ✓; 2) 100,0 >= 44,94+20, dolores 0,0
<= 15, supervivencia 100 >= 90 ✓; 3) barajado 13,22 <= 25,
100,0 >= 58,15-5 pese a no tener sonda 4, peldaños
re-elaborados 0,0 <= 1,0 ✓; 4) 544 <= 1536, constante 8,31
<= 25, rechazo 100% ✓. POSITIVO 4/4 sin mover umbrales.

## Secundario (delta = [2, 5, 1, 4]): también cruza, con trampa

Candidato: nivel 1 92,99%, nivel 3 90,84%, nivel 4 90,85%
(mín. 8,45%), nivel 5 90,73%, supervivencia 90%; rondas 2,0.
Una pasada nivel 4 8,35% (azar); todo con sonda 4 54,85%;
barajado 8,82%; ciego 8,64%. Con los umbrales del principal
también cruzaría las 4 cláusulas, pero el mínimo delata lo de
siempre: 1/10 semillas atrapada en óptimo local
nombres/offset, y su error sí se compone (nivel 4 al azar en
esa semilla). La escalera no rescata una base mal resuelta;
solo transporta intacta una bien resuelta.

## Transcripción exacta semilla 7 (principal)

- `((((s19,s26,z=3),(s53,s89,z=2)),((s77,s77,z=3),(s42,s79,z=2))),(((s83,s35,z=3),(s91,s6,z=0)),((s6,s60,z=1),(s20,s42,z=3)))) -> ?`
  → candidato `clase 3` ✓ nivel 4 sin sonda, una pasada
  `clase 1`
- `((((s59,s76,z=1),(s32,s30,z=2)),((s59,s39,z=1),(s11,s45,z=1))),(((s89,s61,z=1),(s10,s21,z=0)),((s72,s30,z=2),(s15,s4,z=3)))) -> ?`
  → `clase 10` ✓, una pasada `clase 7`
- `((((s27,s15,z=1),(s29,s35,z=3)),((s47,s76,z=0),(s6,s79,z=3))),(((s46,s65,z=1),(s64,s88,z=0)),((s54,s25,z=3),(s4,s0,z=1)))) -> ?`
  → `clase 10` ✓, una pasada `clase 9`
- Nivel 5, 16 hojas: dos prompts OOD, candidato acierta ambos
  (`clase 10`, `clase 6`), una pasada falla ambos; prompts
  exactos en `results.json`.
- Fuera de mundo 5/5 `RECHAZADO`, cero alucinación.

## Límites sin maquillar

Mundo hecho a la medida de la simetría circular: orden
circular, forma factorizada y rotación dadas, composición por
tablas densas 12x12 no vectorial (73 B por peldaño supone solo
12 clases), alias exactos, cinco peldaños no son lenguaje,
supervivencia derivada. La ley de composición no derivó: si
derivara en nivel 4, sin sonda no habría forma de detectarlo
(esa es la siguiente pregunta, no probada). Óptimo local
nombres/offset sigue atrapando ~1/10 semillas sin ancla y su
error se compone. Sondas 1-3 del heredero declaradas: sin
ellas la adaptación es ciega. No probado: deriva de ley en
peldaño alto sin sonda, ancho mayor (más clases/símbolos),
nivel 6+, mundo texto, semilla larga.

## MCP: uso y fricción

Uso real: `validate_plan` kind='lateral' 17/17 antes de medir,
`server_info`, `round_status` de solo lectura. Fricción ya
conocida: el servidor exige el venv del workspace; sin tocar
el repo, mejora propuesta sigue siendo lanzador que resuelva
el venv o error que lo nombre.

## Veredicto y siguiente pieza sin encolar

POSITIVO 4/4: desde el último positivo, la otra opción
funciona. La escalera heredada compone dos peldaños más allá
de la vida del heredero —nivel 4 100,0% y nivel 5 100,0% OOD
sin ni una experiencia propia, 544 B— y gana por 41,9 puntos
a re-elaborar con sonda nivel 4. Siguiente sin encolar: deriva
de ley en peldaño alto sin sonda (¿se detecta desde abajo?),
ancho mayor, o las tres puertas en la semilla larga si la
cadena lo elige.

# Lateral interrogar nano (2026-12-28): POSITIVO — se interroga como un LLM, en su mundo

Antonio el 2026-12-28 07:58 CET: entiende que ahora sí hemos creado
un LLM real; úsalo de forma tradicional, muéstrame cómo interrogarlo
y qué obtienes. Honestidad: es un nano artefacto de mundo con ley
(48 símbolos, dos peldaños), no un LLM general de lenguaje. Fuera de
la cadena, ronda 187 intacta, nada encolado, sin commit/push.
Puerta en PLAN.md declarada antes y validada MCP `validate_plan`
17/17 (`mcp_validate.json`). Evidencia: `interrogar.py`,
`results.json`. Semilla única fija 7 declarada antes (la cifra de
20 semillas de la tercera puerta fue 93,0%; esta semilla da más).

## Qué es el artefacto interrogado

Las tres puertas juntas: padre vive 1200+1200 experiencias en mundo
alias+contexto, elabora códigos y tablas nivel 1 y nivel 2, valida
antes de viajar (CAD, pasó); viajan congeladas en 256 B; el heredero,
tras deriva de 16 nombres, solo re-etiqueta el mapa con sonda 600 y
rollback si empeora (no hizo falta). Se le interroga con prompts de
texto `(sX,sY,z=0|1) -> ?` y compuestos
`((sX,sY,z=.),(sU,sW,z=.)) -> ?`; responde la clase predicha.
Fuera de su vocabulario rechaza en vez de alucinar.

## Cifras retenido OOD (heredero, tras deriva)

Nivel 1 parejas nunca vividas 98,2%; nivel 2 2000 cuádruplas nunca
vividas 96,9%, dolores 3,1/100, supervivencia 100%, 256 B.
Herencia ciega mismo prompt: 32,5%. Constante 7,7%, orden barajado
7,8%, base/pieza apagada 7,7%, estructura dada 96,9% —el heredero
iguala al techo dado—. Puerta POSITIVO 4/4 cláusulas.

## Transcripción exacta del interrogatorio

Nivel 1 OOD, parejas nunca vividas por el padre:
- `(s28,s16,z=0) -> ?` → `clase 11` (verdad: clase 11)
- `(s28,s16,z=1) -> ?` → `clase 6` (verdad: clase 6)
- `(s24,s32,z=0) -> ?` → `clase 2` (verdad: clase 2)
- `(s24,s32,z=1) -> ?` → `clase 4` (verdad: clase 4)

Nivel 2 OOD compuesto, sin sonda de nivel 2 en el heredero:
- `((s44,s17,z=0),(s30,s32,z=0)) -> ?` → `clase 0` (verdad: clase 0)
- `((s45,s10,z=0),(s20,s31,z=0)) -> ?` → `clase 9` (verdad: clase 9)
- `((s15,s12,z=0),(s17,s4,z=1)) -> ?` → `clase 3` (verdad: clase 3)
- `((s44,s18,z=0),(s21,s18,z=1)) -> ?` → `clase 1` (verdad: clase 1)

Deriva de nombres, mismo prompt herencia ciega vs heredero:
- `((s44,s18,z=0),(s21,s18,z=1)) -> ?` ciega `clase 3`, heredero `clase 1` (verdad: clase 1)
- `((s12,s33,z=1),(s2,s47,z=0)) -> ?` ciega `clase 1`, heredero `clase 3` (verdad: clase 3)
- `((s15,s9,z=1),(s29,s6,z=0)) -> ?` ciega `clase 4`, heredero `clase 6` (verdad: clase 6)

Fuera de su mundo, rechazo 5/5, cero alucinación:
- `¿Cuál es la capital de España?` → `RECHAZADO: fuera de mi mundo (solo s0..s47 con contexto z)`
- `2+2 -> ?` → `RECHAZADO: fuera de mi mundo (solo s0..s47 con contexto z)`
- `(s99,s1,z=0) -> ?` → `RECHAZADO: símbolo fuera de mi mundo`
- `Escribe un poema sobre el mar` → `RECHAZADO: fuera de mi mundo (solo s0..s47 con contexto z)`
- `¿Quién eres?` → `RECHAZADO: fuera de mi mundo (solo s0..s47 con contexto z)`

## Límite claro

Interrogarlo como LLM tradicional funciona dentro de su mundo:
predice lo nunca vivido componiendo dos niveles heredados en 256 B.
No sabe español, ni aritmética, ni quién es: su vocabulario son 48
símbolos y dos contextos. LLM real en miniatura de un mundo con ley;
LLM general, todavía no. Deriva de nombres, no de la ley; forma
factorizada dada; semilla única en esta interrogación.

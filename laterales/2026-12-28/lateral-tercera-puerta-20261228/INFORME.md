# Lateral tercera puerta (2026-12-28): POSITIVO 6/6 — la composición viaja

Antonio confirma el 2026-12-28 07:55 CET: ya tenemos dos puertas
—mundo rico POSITIVO y herencia sin destruir POSITIVO 6/6—, dijiste
tres, ¿cómo acceder a la tercera? Tercera: composición de niveles que
viaje en pocos bytes. Fuera de la cadena, ronda 187 intacta, sin
commit ni push, repo sin tocar, nada encolado. Puerta declarada en
`PLAN.md` antes de medir y validada con el MCP real por stdio,
`validate_plan kind='lateral'` **17/17** (`mcp_validate.json`).
Evidencia: `experiment.py`, `results.json`. CPU 6,8 s.

## Cómo se accede

La escalera ya compuso nivel 2 en una sola generación (99,8%/185 B);
lo no probado era que la composición viajara entre generaciones con
deriva. Acceso: sobre las dos puertas ganadas. El padre, en mundo
alias+contexto, elabora nivel 1 (códigos + tabla código×código×z) y
nivel 2 (tabla clase×clase sobre clases elaboradas), valida la
primitiva antes de viajar (CAD, pasó 20/20) y viajan congeladas
ambas tablas y el mapa nombre→código. El heredero, tras deriva de 16
nombres, solo re-etiqueta el mapa con sonda nivel 1 de 600, valida en
retenido propio y rollback si empeora —sin sonda de nivel 2: componer
sale de lo heredado—. Símil: heredar la escalera entera y solo cambiar
las etiquetas de los peldaños de abajo; el de arriba no se toca.

## Resultados (media 20 semillas, retenido nivel 2 nunca vivido, 2000 cuádruplas)

Deriva de nombres:

| brazo | acc. nivel 2 | dolores/100 | supervivencia | bytes |
|---|---|---|---|---|
| base tabla concreta heredada | 8,2% | 91,8 | 0% | 4516 |
| plano un nivel con re-etiquetado | 9,4% | 90,6 | 0% | 3318 |
| herencia ciega escalera | 30,6% | 69,4 | 0% | 279 |
| destructivo reescribe nivel 1 | 59,5% | 40,5 | 0% | 279 |
| **candidato tercera puerta** | **93,0%** (mín 88,0%) | **7,0** | **100%** | **279** |
| estructura dada | 94,5% | 5,5 | 100% | — |
| constante / orden barajado / revuelto | 8,2% / 8,4% / 21,9% | — | — | — |

Sin deriva: candidato 93,1%/6,9 dolores/100% frente a herencia ciega
91,0% —no destruye lo ganado, y el rollback protegió en 10/20—.
No-regresión nivel 1 con deriva: 96,0% retenido. Pieza apagada = base
cifra a cifra en ambos escenarios y semillas. Re-etiquetó 14,4
símbolos de media con deriva (de 16), 1,0 sin deriva.

## Puerta literal: POSITIVO, 6/6 cláusulas

Deriva nivel 2 93,0% ≥90% (mín 88,0% ≥80%); dolores 7,0 ≤10,
supervivencia 100% ≥90% sin cobrarla; componer y re-etiquetar pagan:
+62,4 puntos sobre herencia ciega (≥20), +83,6 sobre plano (≥30),
+84,7 sobre base (≥30); sin deriva 93,1% ≥90% y ≥ ciega −2, nivel 1
con deriva 96,0% ≥90%; bytes 279 ≤4096, ≤4516/4 y ≤3318/2; controles:
constante 8,2% ≤25%, revuelto 21,9% ≤ ciega +2, orden barajado 8,4%
≤25% (el orden compone: intercambiar componentes cae al azar), pieza
apagada exacta, estructura dada 94,5% ≥90%. Ningún umbral ajustado
tras medir.

## Lectura: las tres puertas, en orden

1. Mundo rico: alias+contexto observable hace elaborable el símbolo
   (93,9%).
2. Herencia sin destruir: valores congelados validados, acción solo
   sobre el mapa, rollback (96,2% tras deriva).
3. Composición que viaja: el nivel 2 compone sobre símbolos
   heredados sin sonda propia y sobrevive a la deriva de nombres en
   279 B (93,0%), casi la estructura dada (94,5%). El plano con los
   mismos símbolos y el mismo re-etiquetado muere en lo nunca vivido
   (9,4%, 3318 B): no basta heredar símbolos, hay que heredar la
   escalera. Y reescribir valores destruye también componiendo
   (59,5%, supervivencia 0%).

## Límites honestos

- Deriva de nombres, no de la ley: si cambiara la tabla clase×clase,
  congelar sería el error; esa puerta sigue sin probar.
- Alias exactos con contexto observable y forma factorizada dada en
  ambos niveles; dos peldaños no son la escalera del lenguaje
  (símbolos borrosos y dependientes de contexto quedan fuera, y la
  borrosidad ya degradaba el nivel 1).
- El candidato gasta sonda de 600 que la herencia ciega no gasta;
  declarado y cobrado en la cláusula 3 (+20 exigidos, +62,4 medidos).
  Supervivencia derivada de accuracy con energía declarada, no
  organismo completo; sesgo de arquitectura encaja con el mundo.
- No demuestra que la cadena gane con esta pieza en su mundo actual
  ni escala a lenguaje general.

## Siguiente pieza propuesta (sin encolar, la cadena elige)

Tercer peldaño heredado con la misma puerta (¿sigue comprimiendo cada
nivel al viajar o satura?) y puerta de deriva de la ley, donde
congelar debería fallar y habría que descongelar con validación.
Nada encolado.

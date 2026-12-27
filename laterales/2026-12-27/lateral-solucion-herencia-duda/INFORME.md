# Lateral solución herencia con duda anotada (2026-12-27): NEGATIVO

Orden de Antonio: «Lanza agentes que exploren posibles soluciones» a
meter elaboración en el organismo sin cobrar supervivencia, pieza 1
de 3 en paralelo. Fuera de la cadena, ronda 187 intacta, sin commit
ni push, repo sin tocar (solo lectura). Puerta declarada en
`PLAN.md` antes de medir, validada con el MCP real por stdio,
`validate_plan kind='lateral'` 17/17 (`mcp_validate.json`);
propuesta en `MCP-PROPUESTA.md`. Evidencia: `experiment.py`,
`results.json`, `ckpt.json`, `run.log`. Reloj 898,8 s con Pool(4) y
contención de las laterales paralelas, dentro del presupuesto
declarado (<30 min); ningún parámetro ajustado tras medir.

## Hipótesis probada

Actuar en la herencia/nacimiento, no en la decisión adulta: el
heredero nace con la duda anotada en sus cuentas heredadas, cada
celda lado×clase mezclada con la clase contraria del mismo lado
según posterior de régimen declarada q=0,25
(cuenta' = 0,75*cuenta + 0,25*cuenta_clase_contraria). Sin capa en
vida, sin tocar la acción adulta, sin bytes nuevos: la duda se
escribe en los mismos 8 bytes de cuentas que ya hereda. Fresh nace
de cero y la pieza no entra, declarado de antemano.

## Base reproducida cifra a cifra

Entrenamiento idéntico: muertes 0,017, comidas 672,03, dolores
35,38, bytes 3021,4 media / 3024 máx. Pieza apagada reproduce la
base 186 cifra a cifra 60/60 en bayas y deriva larga; fresh
candidato reproduce la base fresh cifra a cifra 60/60 en deriva
larga (88,3 %/75,63/10,25), como se declaró. Dosis al nacer: cuota
decisiva media absoluta 1,000 -> 0,494 candidato, 0,004 constante,
1,000 revuelto. Bytes candidato máx 3024, sin bytes nuevos; cuenta
máxima tras la mezcla 119.

## Resultados (60 semillas, supervivencia % / comidas / dolores)

| brazo, deriva larga | heredero | fresh |
|---|---|---|
| base 186 | 80,0 / 68,23 / 9,92 | 88,3 / 75,63 / 10,25 |
| **candidato duda al nacer** | **86,7 / 63,22 / 13,22** | 88,3 / 75,63 / 10,25 (= base) |
| constante (cuota cero) | 35,0 / 36,32 / 29,75 | — |
| revuelto (lado contrario) | 80,0 / 68,23 / 9,92 (= base) | — |
| ablación veto | 76,7 / 64,48 / 9,50 | — |
| ablación escritura | 81,7 / 62,22 / 15,13 | — |
| ablación graduada | 75,0 / 62,82 / 11,23 | — |

No-regresión: bayas heredero 100,0 % pero comidas 119,50 -> 113,88
y dolores 0,52 -> 7,23; deriva vieja heredero 88,3 % con comidas
74,15 -> 65,83 y dolores 8,00 -> 11,02. Nivel 5 intacto: 91,07
comidas frente a 91,08 base. Las tres ablaciones adultas reproducen
hoy cifra a cifra (veto, escritura y graduada), así que la
envoltura es la misma y lo que cambia es dónde actúa la pieza.

## Puerta literal: NEGATIVO

Cláusula cuello invertida en dolores: 9,92 -> 13,22 (pedía <=8,92),
comidas 68,23 -> 63,22 (margen >=66,23), aunque supervivencia sube
80,0 -> 86,7 %. No-regresión rota en bayas y deriva vieja (dolores
+6,71 y +3,02 frente a margen +1,0; comidas -5,62 y -8,32 frente a
-3,0). Ni PARCIAL: los dolores no bajan en ningún brazo con pieza.
Controles constante y revuelto no cruzan la cláusula cuello, como se
declaró, pero el revuelto resultó inerte: mezclar con el lado
contrario y misma clase no cambia la cuota (1,000 -> 1,000) porque
las celdas heredadas son puras y simétricas entre lados; es un
control débil, declarado aquí, no un control que certifique.

## Dónde se perdió

La duda al nacer sí mueve el trueque, pero en la dirección mala
para la puerta: cuota encogida a la mitad desde el nacimiento hace
al heredero escuchar menos la ley heredada en todas partes, también
donde era buena. En deriva larga compra supervivencia (+6,7
puntos) pagando dolores (+3,30) y comidas (-5,01); en bayas y
deriva vieja solo paga. Es la cuarta acción que falla sobre el
mismo cuello, ahora desde el nacimiento: vetar cobra
supervivencia, escribir cobra dolores, graduar cobra ambas, y
dudar al nacer cobra dolores y comidas a cambio de supervivencia.
Lección medida: atenuar la ley heredada, sea en la decisión o en la
herencia, mueve el trueque dolores/supervivencia/comidas sin
mejorarlo; lo que falta no es dudar más de lo heredado, es saber
cuándo la ley cambió sin pagar la duda en los mundos donde no
cambió.

## Límites honestos

Subconjunto de la puerta (bayas, deriva vieja/larga, nivel 5,
bytes), una sola forma de duda al nacer (mezcla con clase
contraria, q=0,25) sin ajustar tras ver la puerta, fresh sin pieza
por construcción, control revuelto inerte por simetría de las
celdas puras. No prueba que toda herencia con duda falle; prueba
que esta, con esta dosis, cobra dolores y comidas.

## Siguiente pieza propuesta (sin encolar, la cadena elige)

No llevar la duda al nacer a la cadena. Si la herencia ha de pagar,
que la duda sea condicional a evidencia de cambio y no un encogido
uniforme desde el nacimiento: p. ej. heredero que nace con dos
juegos de cuentas (ley heredada y ley contraria) y elige por
posterior vivida sin atenuar ninguna, misma puerta cuello. Nada
encolado.

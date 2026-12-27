# Lateral auditoría anti-atajo (2026-12-27): PARCIAL en la puerta literal

Orden de Antonio: «Usa agentes y pruebAlo todo», sobre arXiv:2612.06114
(«Emergent Symbols or Reasoning Shortcuts?») de la revisión de hoy.
Fuera de la cadena, ronda 187 intacta, sin commit ni push, repo sin
tocar. Puerta declarada en `PLAN.md` antes de medir y validada con el
MCP real por stdio, `validate_plan kind='lateral'` **17/17**
(`mcp_validate.json`). Evidencia: `experiment.py`, `results.json`.
CPU 54,9 s. Sin incidentes; ningún umbral ajustado tras medir.

## Pregunta y diseño

¿El símbolo elaborado (99,8%/113 B) y la escalera (99,8%/185 B) leen
la equivalencia o memorizan el rol del token? Mismo aprendiz sin
cambios, artefacto congelado tras la vida, 20 semillas, azar 8,3%.
Suite 1: vida original, retenido con posiciones permutadas y
sustitución por alias; escalera con componentes intercambiadas,
posiciones dentro de pareja permutadas y sustitución por alias.
Suite 2, la dura: vida con roles fijos (x solo en L, y solo en R),
retenido en rol y con roles intercambiados (RxL nunca vivido).
Suite 3: alias nuevos fuera de la vida, colocados con 6 sondas cada
uno (72 experiencias extra declaradas, mismo ruido 5%).

## Resultados (media 20 semillas)

Suite 1, artefacto original:

| evaluación | B3 símbolo | M memorizador | A tabla |
|---|---|---|---|
| E0 retenido original | 99,81% | 70,08% | 7,68% |
| E1 posiciones permutadas | 99,83% | 79,56% | 38,93% |
| E2 sustitución por alias | 99,88% | 79,71% | 40,07% |
| escalera E0 | 99,76% | — | 8,26% |
| escalera componentes intercambiadas | 99,76% | — | 8,27% |
| escalera dentro de pareja permutado | 99,76% | — | 8,28% |
| escalera sustitución por alias | 99,78% | — | 8,28% |

Suite 2, roles fijos en vida:

| brazo | en rol (LxR retenido) | roles intercambiados (RxL) |
|---|---|---|
| **B3 símbolo original** | 70,24% | **8,33% = azar** |
| B3-sym (perfil bidireccional) | 96,01% | 8,33% = azar |
| B3-symT (+ respaldo transpuesto) | 96,01% | 98,85% |
| M memorizador de rol | 70,24% | 8,33% = azar |
| A tabla / constante | 6,81% | 8,33% |

Suite 3, alias nuevos: colocación correcta 99,17% de tokens; parejas
con token nuevo 98,72% (nuevo×conocido 98,85%, conocido×nuevo 98,84%,
nuevo×nuevo 98,06%); sin sondas 8,40% = azar. Controles: constante
7,68%, revuelto 7,69% (suite 1), 8,30% (escalera), 8,33% (suite 2);
pieza apagada = A cifra a cifra en las 20 semillas en las tres
suites; estructura dada 99,90%. Bytes B3 112,7 <= A 1739,6; escalera
184,7 B. Dolores <= 10 en toda evaluación que cruza el 90%.

## Puerta literal: PARCIAL, 6/7 cláusulas

Cruzan réplica, posiciones permutadas, sustitución por alias, alias
nuevos, controles y bytes/dolores. Falla la cláusula 5, roles
intercambiados: B3 8,33% frente a >= 90% declarado. Veredicto PARCIAL
según lo declarado: símbolo real dentro del rol, atado al rol entre
roles.

## Cuánto del 99,8% sobrevive

- Posiciones permutadas y sustitución por alias: sobrevive entero
  (99,83% y 99,88%; escalera 99,76-99,78% en los tres intercambios).
  Dentro de su distribución, el símbolo lee equivalencia, no identidad
  del token: el memorizador se queda en 70-80% donde B3 da 99,8%.
- Alias nuevos: sobrevive con experiencia mínima de colocación
  (98,72% con 6 sondas); sin sondas, azar. La experiencia de colocar
  no es sustituible por el artefacto solo.
- Roles intercambiados tras vida con roles fijos: no sobrevive nada
  (8,33%, ratio de supervivencia 0,083 sobre E0). Ni el perfil
  bidireccional rescata: B3-sym agrupa bien en ambos lados (96,01% en
  rol) pero su tabla de códigos solo tiene claves LxR; la consulta RxL
  no existe en el artefacto. Solo rescata declarar la simetría como
  estructura extra (B3-symT, respaldo transpuesto: 98,85%). Es decir:
  la equivalencia elaborada es local al rol; cruzar roles exige una
  estructura que el artefacto no contiene (simetría declarada, o una
  representación de valor que viva en ambos lados).

Matiz de escasez declarado: el 70,24% en rol de B3 (idéntico al
memorizador) no es fallo del símbolo en rol, es cobertura: los tokens
R quedan códigos singleton (36 códigos) y ~1/4 de claves código×código
del retenido nunca se vivieron por el reparto de parejas; B3-sym, que
agrupa también R, da 96,01% en rol. El colapso intercambiado, en
cambio, es estructural: ninguna clave RxL existe, con cualquier vida.

## Límites honestos

- La suite 2 es distribución nueva: la lateral original nunca prometió
  roles fijos en vida. Fallarla acota el símbolo («equivalencia dentro
  del rol»), no refuta el 99,8% en su mundo; pero impide venderlo como
  símbolo sin rol, que es justo la advertencia de arXiv:2612.06114.
- Alias exactos y ley simétrica, como las laterales auditadas. Con ley
  asimétrica, E1 dejaría de ser gratis y la simetría declarada de
  B3-symT sería falsa: haría falta representación de valor, no
  transposición.
- La colocación de alias nuevos usa argmax de fila sin umbral; con
  alias parciales o ruido mayor puede degradar, no medido aquí.

## Siguiente pieza propuesta (sin encolar, cadena elige)

Símbolo con representación de valor compartida entre roles (código
como posición en una escala aprendida de las ecuaciones vividas, sin
dar la ley aditiva) y misma auditoría con ley asimétrica, donde la
transposición no puede rescatar: puerta B3-valor >= 90% con roles
intercambiados y M a azar, o el cruce de roles sigue siendo estructura
dada. Nada encolado.

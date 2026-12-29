# Go para obtener inteligencia (2026-12-29)

Antonio el 2026-12-29 10:30 CET: «usalo para obtener
inteligencia» — el juego Go. Todo con MCP
(`validate_plan` 17/17 antes de medir, mas `server_info` y
`round_status` de solo lectura; ronda 187 intacta, nada
encolado, sin push).

## Facil

Go es casi solo organizacion: piedras que se tocan forman
grupo, grupo sin aire muere. El aprendiz no conoce las
reglas: juega partidas propias en tablero 4x4 intentando
jugadas al azar, el mundo acepta o rechaza, y el anota lo
vivido. De esa vida elige, entre una familia de hipotesis
declarada, la unica que reproduce exactas sus partidas:
adyacencia 4, capturar solo grupos sin libertades, capturar
antes de juzgar suicidio, suicidio prohibido, territorio =
region vacia tocando un solo color. En 10/10 semillas la
hipotesis verdadera fue la unica perfecta en su vida.

Con esa receta de **8 bytes** deduce posiciones nunca
vividas: **legalidad+captura 100%** en preguntas selladas
balanceadas por clase (ilegal / legal sin captura /
captura 1 / captura >= 2, 300 por clase y semilla) y
**territorio 100%** balanceado (negro / blanco / neutro,
300 por clase). Los mismos 8 bytes con la geometria
barajada caen a **37,4%** y **52,9%**; la constante, a
25% y 33,3%; la tabla que memoriza sus ~4.574 intentos
(41.163 bytes de media, mas de 5.000x el artefacto) cae a
**25%** ante lo no visto: memorizar partidas no deduce,
la relacion grupo-libertad si.

**I = (100 - 37,4) / 8 x 1000 = 7.825** en la escala de
hoy. Alcance teorico tablero-jugada-jugador:
3^16 x 16 x 2 = 1.377.495.072 combinaciones,
172.186.884 por byte — cifra teorica declarada: la
mayoria de esos tableros no son alcanzables en partida,
no es comparable con alcances enumerados de otras
laterales. Vida: 60 partidas y 4.431-4.727 intentos por
semilla; sellado de semillas distintas, posiciones y
preguntas excluidas de lo vivido.

## Puerta (declarada antes en PLAN.md)

| Clausula | Umbral | Medido | Cruza |
|---|---|---|---|
| 1 legalidad+captura sellado | >= 95% | 100% | si |
| 2 territorio sellado | >= 90% | 100% | si |
| 3 revuelto y constante | <= 65% | 37,4 / 25% y 52,9 / 33,3% | si |
| 4 tabla memoriza, >= 100x bytes | <= 65% | 25%, 41.163 B | si |
| 5 I, alcance, vida, hipotesis | declarado | arriba | si |

**Veredicto: POSITIVO 5/5**, sin necesidad de retorno y
correccion.

## Limites honestos

Tablero 4x4, sin ko ni superko, territorio de region y no
puntuacion completa con prisioneros. La familia de
hipotesis se da declarada y los valores se descubren de la
propia vida: no descubre la forma desde cero. Esto mide
deducir las reglas —legalidad, captura, territorio—, no
jugar bien: la estrategia de Go (que jugada conviene) no
se ha medido y es donde vive la inteligencia extensa del
19x19. Siguiente pieza sin encolar: proponer la familia
desde relaciones de adyacencia sin declararla, y fuerza de
juego contra rival en 5x5/9x9 aprendiendo de partidas
propias.

Ficheros: `PLAN.md`, `mcp_validate.py` / `mcp_validate.json`,
`experiment.py`, `results.json`.

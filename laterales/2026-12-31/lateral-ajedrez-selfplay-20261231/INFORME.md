# Ajedrez self-play (2026-12-31)

**POSITIVO, todo con MCP** (`validate_plan` 16/16 antes de
medir, más `server_info`/`round_status` solo lectura;
ronda 187 intacta, nada encolado, sin push).

Fácil: sí, juega contra sí mismo y aprende de sus propias
partidas. Empezó moviendo al azar; tras 600 partidas contra
sí mismo descubrió solo qué piezas valen más y que empujar
peones gana. En partidas selladas nunca vividas arrasa al
aleatorio y gana también a la base con valores dados.

## Cómo

Tablero completo simplificado declarado: posición inicial,
legales con seguridad del rey, jaque/mate/ahogado, doble
paso, promoción a dama; sin enroque ni captura al paso.
Tope 80 medias jugadas, adjudicación por material clásico
al tope (declarado). Jugador voraz a 1 jugada con evaluación
lineal de 8 rasgos dados (conteo P/N/B/R/Q, avance de
peones, centro, jaque); pesos iniciales cero. Vida: 3
generaciones × 200 partidas contra sí mismo (epsilon 0,15,
apertura aleatoria de 4 medias jugadas). Tras cada
generación, ridge en fórmula cerrada (sin gradientes, sin
maestro) de rasgos de sus posiciones al resultado final,
acumulando 20.332 posiciones propias.

Valores descubiertos solos, orden correcto:
Q 0,504 > R 0,281 > N 0,236 > B 0,187 > P 0,028, y avance
de peones 0,558 (el rasgo que más pesa: coronar gana).
Mates en vida: 53/200 en gen0 → 77/200 en gen1 y gen2.

## Sellado (semillas 9000.., 40 partidas por cruce, colores alternados)

| Cruce | Puntuación | G/T/P |
|---|---:|---|
| Aprendiz vs aleatorio | **100%** | 40/0/0, 40 mates |
| Aprendiz vs revuelto (mismos 16 B) | **75%** | 29/2/9 |
| Aprendiz vs base material dada | **61,25%** | 22/5/13 |
| Gen0 (pesos cero) vs aleatorio | 45% | 15/6/19 |
| Constante (primera legal) vs aleatorio | 65% | 23/6/11 |

Puerta: 100 ≥ 70, 75 ≥ 60, mejora +55 puntos sobre gen0
≥ 15, legalidad 100% (0 ilegales en vida y sellado),
determinismo idéntico al repetir. I = 1562,5 en 16 bytes.
CPU 166 s.

## Límite honesto

Fuerza de patio, no de motor: voraz a 1 jugada sin búsqueda
profunda, forma de rasgos dada (valores descubiertos),
adjudicación por material al tope enseña material, sin
enroque/al paso, y el suelo constante ya saca 65% contra el
aleatorio (el aleatorio es muy débil). Ganar 61,25% a la
base material viene sobre todo de la carrera de peones que
descubrió, no de táctica. Contra un humano o un motor no
está demostrado nada. Siguiente sin encolar: búsqueda a
2-3 jugadas con esta evaluación y self-play de finales.

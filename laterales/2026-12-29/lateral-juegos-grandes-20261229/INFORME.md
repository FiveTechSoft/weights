# Juegos grandes: Go 9x9 con ko + ajedrez completo (2026-12-29)

Antonio: «sigue construyendo mas y mas complejas», «lo
mas complejas que puedas». Todo con MCP (`validate_plan`
17/17 en PLAN.md y 17/17 en PLAN-CORRECCION.md, antes de
medir; ronda 187 intacta, nada encolado, sin push).

## Fácil

Escalamos los dos juegos de hoy a su forma grande. Go de
4x4 sin ko a **9x9 con ko**: el aprendiz vive 2500
transiciones intentando jugadas (177 donde el ko decide)
y elige la hipótesis que reproduce exactas su vida
—adyacencia 4, captura sin libertades, suicidio
prohibido, ko simple—. Ajedrez de miniatura a **completo**:
doble paso, captura al paso, enroque con derechos y
casillas atacadas, promoción a las cuatro, seguridad del
rey, jaque, mate y ahogado; vive 21.339 ejemplos de
partidas aleatorias más 600 especiales construidos, y
descubre patrones por pieza e interruptores especiales
(los cinco verdaderos en 9/10 semillas).

Principal honesto: el juego cruzaba todo, pero el
artefacto de ajedrez contaba 2092 contextos = 3663 bytes
y la tabla solo viajaba con 46x (puerta: >= 100x).
Retorno y corrección, una cosa: guardar solo
desplazamientos legales compartiendo destino vacío/enemigo
salvo contradicción (el peón). 115 patrones, **202 bytes**,
y las predicciones incluso mejoraron: compartir destino
generaliza, como esta mañana.

## Cifras (medias de 10 semillas, sellado balanceado)

| Pregunta | Principal | Corrección |
|---|---:|---:|
| Go legalidad+captura 9x9 | 100,00% | **100,00%** |
| Go subclase ko | 100,00% | **100,00%** |
| Go territorio | 100,00% | **100,00%** |
| Go revuelto / tabla 35.000 B | 49,14% / 25,00% | igual |
| Ajedrez legal completo | 99,84% | **99,95%** |
| Ajedrez captura | 99,26% | **99,92%** |
| Ajedrez jaque | 95,55% | **99,60%** |
| Ajedrez mate/ahogado | 90,48% | **93,33%** |
| Ajedrez especiales | 99,30% | **99,45%** |
| Ajedrez revuelto / tabla 170.711 B | 60,90% / 50,72% | 60,88% / 50,72% |
| Bytes ajedrez | 3663 | **202,25** |

Go: artefacto 10 B, I = (100 − 49,14)/10 × 1000 =
**5086**; alcance log10(3^81 × 81 × 2) = 40,86, es decir
~7,2×10^40 preguntas deducibles en 10 bytes. Ajedrez:
I = (99,95 − 60,88)/202,25 × 1000 = **193,3**; alcance
24.192 preguntas base, 119,6 combinaciones/byte.
Combinado: 212,25 B, I = **211,8**. Veredicto corrección:
**POSITIVO 5/5** con la misma puerta.

Honestidad: en 1/10 semillas el interruptor de seguridad
del rey se eligió mal (muestra de búsqueda insuficiente)
y esa semilla da mate 33,33%; la media cruza sin mover la
puerta. En Go quedan 2 hipótesis exactas por semilla
(regla de territorio indistinguible en la vida vivida);
ambas deducen igual el sellado.

## Límite honesto

Familia de hipótesis y forma de representación dadas,
valores descubiertos viviendo. Go 19x19, superko completo,
puntuación con prisioneros y estrategia fuera; ajedrez sin
valoración, tablas ni juego contra rival. Lo adquirido es
la organización completa de las reglas de ambos juegos en
212 bytes, no la fuerza de jugarlos.

Ficheros: PLAN.md, PLAN-CORRECCION.md, experiment.py,
experiment-principal.py, mcp_validate.py/.json,
mcp_validate_correccion.py/.json, results.json,
results-principal.json.

# Go self-play (2026-12-31)

**POSITIVO en puerta, todo con MCP** (`validate_plan`
16/16 antes de medir en plan principal y addenda dinamica;
ronda 187 intacta, nada encolado, sin push).

Facil: si, aprende a jugar a Go jugando consigo mismo,
a nivel de patio. Empezo con pesos cero (mover al azar);
tras 3 generaciones x 120 partidas contra si mismo,
reescribiendo sus 8 pesos tras cada generacion con ridge
en formula cerrada desde los resultados de sus propias
partidas (sin maestro, sin gradientes), en sellado nunca
vivido, 30 partidas por cruce, colores alternados:

| Cruce | Puntuacion |
|---|---:|
| Aprendiz vs aleatorio | **73,3%** (22/30) |
| Aprendiz vs revuelto (mismos 16 B) | **73,3%** (22/30) |
| Aprendiz vs base clasica dada | 23,3% (7/30) |
| Gen0 pesos cero vs aleatorio | 56,7% |
| Constante vs aleatorio | 13,3% |

Mejora +16,7 puntos sobre gen0, 0 jugadas ilegales,
determinismo identico al repetir el sellado, I=1458,3
en 16 bytes, CPU 34,8 s. Pesos finales: influencia
0,258, prisioneros 0,264, grupos rival 0,226, borde
-0,183 (evita el borde), piedras -0,077 y territorio
-0,055 (rasgos correlacionados: la senal la cargan
influencia/prisioneros/grupos, no es una valoracion
clasica limpia).

Limite honesto: la metrica secundaria declarada no
cruza: contra la base clasica dada (piedras+territorio+
prisioneros voraz) solo 23,3%, bajo el 35% de fuerza
util. Voraz a 1 jugada sin busqueda ni lectura de
vida/muerte, rasgos dados con valores descubiertos,
7x7 no 19x19, pasa pronto (la partida de muestra dura
29 jugadas), puntuacion al tope con fronteras abiertas.
Contra humano o motor, nada demostrado. Aprende de
verdad, juega flojo: como el ajedrez, patio, no motor.

## Pagina dinamica del libro

`pagina.html` autonoma generada desde `results.json`
sin cifras a mano: replay jugada a jugada de una partida
self-play con pesos finales (29 jugadas, gana blanco
por 4,5 con komi), selector de generacion con los 8
pesos cambiando (cero -> finales), tabla sellada y
limites. Puerta de `PLAN-DINAMICA.md` POSITIVA
verificada por `verify_page.py`: datos embebidos ==
results.json, replay legal con tablero final exacto,
pesos distintos inicial/final, sin recursos externos,
regeneracion byte-identica (sha256 94764715...).
Parche en `parche/pagina-go-selfplay.html` + README,
sin aplicar al repo: entra con el parche web-libro al
cierre de la 187. La pagina muestra datos reales; no
entrena en el navegador, declarado en la propia pagina.

Siguiente sin encolar: busqueda/rollouts con la
evaluacion aprendida, evitar pasar pronto y escalar
a 9x9.

# Sudoku interrogado (2026-12-30)

**POSITIVO 6/6, todo con MCP** (`validate_plan` 17/17 antes
de medir; ronda 187 intacta, nada encolado, sin push).

Fácil: le preguntamos cosas que nunca vivió al aprender
(solo vivió «¿es legal este intento?») y responde
deduciendo, con el por qué, y se abstiene fuera de su
mundo. 100 preguntas selladas por tipo, semillas nuevas,
su regla heredada de 8 bytes, 0 etiquetas nuevas.

| Pregunta nueva | Interrogado | Revuelto | Constante |
|---|---:|---:|---:|
| ¿Qué dígito falta? | **100%** | 0% | 12% |
| ¿Por qué? (citas verificadas) | **100%** | 0% | 0% |
| ¿Puede ir este dígito aquí? | **100%** | 58% | 50% |
| Cita del conflicto en los no | **100%** | 34% | 0% |
| ¿Dónde puede ir en esta fila? | **100%** | 15% | 42% |
| ¿Está roto este tablero? | **100%** | 50% | 50% |
| Par en conflicto citado | **100%** | 0% | 0% |
| Abstención fuera del mundo | **100%** | 100% | 0% |

I=8656,2 en 8 bytes, determinismo idéntico, CPU 0,067 s.

Ejemplo real de interrogatorio (celda fila 3, columna 9,
1-indexado; tablero ralo):

```
. . . . . . . . .
. . . . . . . 5 .
6 . . 4 7 3 . 1 ?
. . . . . . . . .
. . . . . . . . .
. . . . . . . . .
. . . . . . . . .
. . . . . . . . 8
. . . . . . . . 9
```

— ¿Qué dígito falta en ? y por qué?
— El 2. El 1 está en su fila (columna 8), el 3, 4, 6 y 7
también en su fila, el 5 en su caja, el 8 y el 9 en su
columna. Solo queda el 2.
— ¿Cuál es la capital de España?
— Fuera de mi mundo.

Límite honesto: el por qué es eliminación por pares, no
cadena larga de razonamiento ni español libre; los tipos de
pregunta los declaramos nosotros, no un humano en lenguaje
abierto, y la abstención es por tipo declarado, no porque
entienda la frase. Es interrogación dentro de su mundo: un
LLM de verdad en su calle, todavía no en la ciudad.
Siguiente sin encolar: por qué de cadena de dos pasos y
preguntas en español con plantillas variadas.

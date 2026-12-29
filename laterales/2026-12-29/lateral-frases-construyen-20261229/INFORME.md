# Las frases construyen la inteligencia (2026-12-29)

**POSITIVO 4/4 tras retorno y corrección, todo con MCP**
(`validate_plan` 17/17 en PLAN.md y 17/17 en
PLAN-CORRECCION.md antes de medir; ronda 187 intacta, nada
encolado, sin push). Principal NEGATIVO honesto: la
respuesta constante era la raíz del árbol y heredaba
estructura (vacio 41,52% > 40); corrección una cosa, sin
dato abstención que cuenta fallo, misma puerta.

## Demostración

Mismo nano, empieza vacío, aprende solo de frases
«Ana es progenitor de Leo.» y «Ana vive en Roma.» (47
frases, 24 personas). Preguntas selladas nunca escritas:
abuelo (2 frases), ciudad del abuelo (3 frases), ancestro
(cadena). Medias de 10 semillas:

| Condición | OOD sellado | Bytes |
|---|---:|---:|
| Vacío | 17,63% | 0 |
| Dosis 25% de frases | 22,70% | 24 |
| Dosis 50% | 34,13% | 48 |
| Estructurado 100% | **100,0%** | 94 |
| Barajado, mismos tokens | 18,82% | 94 |
| Aisladas, sin acumular | 17,63% | 2 |
| Constante | 17,63% | 0 |

Directo estructurado 100%, barajado 3,0%. I = (100 −
18,82)/94 × 1000 = **863,7**. Rechazo fuera de mundo 100%.
Determinismo repetido idéntico salvo cpu_seconds.

Fácil: los mismos tokens barajados no construyen nada
(18,82%, azar); las mismas frases sin acumular tampoco
(17,63%): hace falta la identidad compartida entre frases
—Leo hijo en una, progenitor en otra— y que el aprendiz
la guarde. Más frases relacionadas, más deducción:
22,70 → 34,13 → 100. Así se demuestra en miniatura que la
inteligencia se construye de las relaciones entre frases.

Límite honesto: forma de extracción y anclaje de plantilla
dados, valores y estructura descubiertos; no es gradiente
ni un LLM real, es el mecanismo demostrado en pequeño.
Extrapolar al LLM real es hipótesis apoyada, no probada
aquí. Siguiente pieza sin encolar: aprendiz estadístico
sin plantilla dada.

# Escalera de inteligencia: aumentar y verificar

Antonio, 2026-12-29 07:46 CET. Puerta declarada en PLAN.md y
validada con el MCP real (`validate_plan` 16/16, sin faltas)
antes de medir; además `server_info` y `round_status`
(ronda 187, consistente), solo lectura. Determinismo repetido:
cifras idénticas salvo cpu_seconds. Ronda 187 intacta, nada
encolado, sin commit ni push.

Definición operativa: **I = (retenido_ood% − control
revuelto%) / bytes que viajan × 1000**, retenido sellado nunca
vivido en cada escalón, medias de 10 semillas. Mismo nano:
48 símbolos, 4 contextos, ley nivel 1 y composición nivel 2.

## La escalera, escalón a escalón

| Escalón | Bytes | OOD sellado | Control | I |
|---|---:|---:|---:|---:|
| 0 Tabla memorizada | 4608 | 7,24% | revuelto 7,24% | 0 |
| 1 Símbolo sin contexto | 28 | 31,41% | revuelto 8,32% | 825 |
| 2 Símbolo + contexto | 32 | 100,0% | revuelto 9,58% | 2826 |
| 3 Composición nivel 2 | 104 | 98,23% | sin componer 16,2% | 870 |
| 4 Herencia (32 nombres derivan) | 104 | 97,95% | ciego 12,76% | 866 |
| 5 Adaptabilidad (ley 2→3) | 104 | 100,0% | sin adaptar 8,18% | 893 |
| 6 Elaborada ×2 bytes, vida ×4 | 208 | 100,0% | — | 447 |

Cada escalón cruza donde el anterior cae: la tabla no deduce
nada retenido; el símbolo agrupa alias y ya deduce 31% sin
contexto; el contexto completa la ley, 100% con 32 B; la
composición responde cuádruplas nunca vividas (98,23% frente
a 16,2% sin componer); la herencia sobrevive a que 32 de 48
nombres cambien, identificando solo el mapa nombre→código con
288 etiquetas de sonda y valores congelados (97,95% frente a
12,76% ciego); la adaptabilidad corrige el cambio de ley con
24 etiquetas y rollback, coeficiente exacto 10/10 semillas
(100% frente a 8,18% sin adaptar). Rechazo fuera de mundo
100%, dolores 0/100, supervivencia 100% (secundaria).

## Veredicto: POSITIVO 6/6 cláusulas

Sí se puede aumentar la inteligencia del nano escalón a
escalón y verificar cada aumento: no añadiendo tamaño, sino
organización —símbolo, contexto, composición— y después
robustez —herencia, adaptabilidad—. Lectura honesta de I: I
toca techo en el escalón 2 porque la tarea nivel 1 ya está
resuelta con 32 B; los escalones 3-5 no suben I, amplían el
alcance (tareas más duras y mundos derivados) manteniendo
~98-100% donde el artefacto anterior colapsa a 8-16%. I sola
no compara tareas distintas: hay que leerla junto al alcance.

Saturación: duplicar bytes y cuadruplicar vida gana 0 puntos
y parte I por la mitad. El techo es la ley misma; elaborar
más allá resta.

Límites honestos: cada escalón añade vida o etiquetas
declaradas (2400 + 600 + 288 + 24), no es gratis; forma
factorizada y familia de composición dadas, se descubren
valores y coeficiente, no la forma; alias exactos, 12 clases;
I es nuestra definición para mundos con ley, no inteligencia
general, y extrapolar a un LLM real sigue siendo hipótesis.
Siguiente sin encolar: meter la escalera en la semilla larga
si la cadena elige, o descubrir la forma sin familia dada.

Fricción MCP anotada: ninguna nueva; `validate_plan` aceptó
el plan a la primera con las frases ya conocidas. Mejora que
el uso sugiere, sin tocar el repo: que el MCP puntúe I de un
artefacto dado su retenido y su control, para no recalcularlo
en cada lateral.

# Inteligencia geométrica: ejemplos construidos y probados

Antonio, 2026-12-29 07:37 CET. Puerta declarada en PLAN.md y
validada con el MCP real (`validate_plan` 17/17) antes de medir;
además `server_info`, `round_status` (ronda 187, consistente) y
`model_summary` sobre Qwen2.5-0.5B local, solo lectura.
Determinismo repetido: cifras idénticas. Ronda 187 intacta,
nada encolado, sin commit ni push.

Definición operativa: **inteligencia I = (OOD% − azar%) / bytes
que viajan × 1000**. Misma información y misma vida; cambia solo
la organización. El control clave: el mismo artefacto con la
geometría barajada —mismos bytes, organización destruida—.

## Ejemplo 1, el dibujo

Roseta de 12 divisiones, tres anillos dividiendo el radio por
raíz de 2, 36 puntos. La tabla guarda la mitad de las
coordenadas (72 B) y deduce **0%** de la otra mitad. La receta
(8 B) deduce el **100%** con error 0,0 mm. La receta barajada
(factor permutado) yerra hasta 30,0 mm. El dibujo «inteligente»
no es el que más tinta guarda: es el que implica lo no dibujado.

## Ejemplo 2, nano nivel 1 (48 símbolos, 4 contextos, vida 2400)

Medias de 10 semillas, parejas retenidas nunca vividas:

| Organización | Bytes | OOD | I |
|---|---:|---:|---:|
| Tabla memorizada | 4608 | 7,53% | −0,17 |
| **Símbolo descubierto** | **32** | **93,65%** | **2666** |
| Símbolo barajado | 32 | 7,59% | −23,2 |
| Constante | 1 | 7,53% | −803 |

Reorganizar la misma vida de tabla a símbolo multiplica lo
deducido por byte por más de 10 000 (I negativa a I 2666) sin
añadir información: el código de cada símbolo se descubre por
descenso por coordenadas sobre las ecuaciones vividas, sin
backprop y sin saber los valores. Barajar los códigos —mismos
32 B— devuelve al azar: la inteligencia está en la organización,
no en el tamaño. Rechazo fuera de mundo 100%.

## Ejemplo 3, escalera nivel 2

Símbolo + tabla de composición aprendida con 600 experiencias:
**91,96% OOD en cuádruplas nunca vividas, 104 B, I 804**.
Memorizar cuádruplas: 8,33% con 1800 B. Composición barajada:
6,86%. Dolores 8,04/100, supervivencia 90% (secundaria).

## Veredicto: POSITIVO 3/3 cláusulas

Dotar de más «inteligencia» al modelo, en esta definición, ya
se puede y se mide: no es añadir pesos, es reorganizarlos para
que impliquen lo no visto —agrupar intercambiables en un símbolo,
componer peldaños—. Cada reorganización se puede puntuar con I
antes y después, con control barajado que debe caer al azar.

Límites honestos: la forma factorizada se da al símbolo
(descubre valores, no la forma); alias exactos y 12 clases;
I es nuestra definición para mundos con ley, no inteligencia
general. Qwen2.5-0.5B leído vía MCP (290 tensores, 494 M
parámetros): no encaja aplicar I sin una sonda de conducta con
ley conocida; no se forzó. Siguiente sin encolar: descubrir la
forma, no solo los valores, o puntuar con I una edición real
con sonda sellada.

Fricción MCP anotada: `validate_plan` exige las frases literales
«presupuesto de bytes a igual coste» y umbral de
`metrica_secundaria`; sin ellas rechaza un plan que sí declara
bytes y métrica secundaria con otras palabras.

# Lateral Falcon: escritura alineada en pesos rapidos (2026-12-29)

Antonio el 2026-12-29 19:49 CET: «Lanza Falcon como
lateral con puerta, todo con MCP». Falcon es de ByteDance
Seed; su repo no trae codigo ni fichero LICENSE, asi que
esto es reimplementacion propia de la idea, sin copiar
codigo ni texto: historia en matriz de pesos rapidos de
tamano fijo, sin KV que crece, escribiendo el valor nuevo
bajo la clave anterior, phi(k_{t-1}) -> v_t.

**Veredicto: principal PARCIAL honesto, correccion
POSITIVO 5/5, todo con MCP** (`validate_plan` 17/17 en
PLAN.md y 17/17 en PLAN-CORRECCION.md antes de medir, mas
`server_info` y `round_status`; ronda 187 intacta, nada
encolado, sin push).

Facil: si escribes cada simbolo bajo la clave del
anterior, al leer con el simbolo actual la matriz devuelve
el siguiente, tambien en simbolos nunca vividos como
clave. Si escribes clave y valor del mismo paso, la matriz
devuelve el mismo simbolo: autoasociacion, inutil para
predecir el siguiente.

Mundo: 48 simbolos, 4 contextos, ley temporal paso por
contexto, claves armonicas por bloque de contexto, matriz
12x48 int8 = 576 bytes que viajan, igual semilla e igual
bytes en todos los brazos, 10 semillas.

| Brazo | OOD sellado A | Retencion B | Adaptacion B | Dolores C/100 | Supervivencia C |
|---|---:|---:|---:|---:|---:|
| falcon alineado | **100%** | **100%** | **100%** | **2,08** | **100%** |
| mismo paso | 0% | 0% | 0% | 100 | 0% |
| revuelto corregido | 5,83% | 2,96% | 1,53% | 97,43 | 0% |
| constante / tabla | 0% / 0% | — | — | — | — |

I = (100 - 5,83) / 576 x 1000 = **163,5**. Rechazo fuera
de mundo 100%. Sonda final tras deriva larga 100%.
Determinismo repetido identico salvo cpu_seconds
(23,7 s la corrida de correccion).

Retorno y correccion con causa: el principal ya daba
falcon 100% en todo, pero el control revuelto tambien
100% y la clausula 4 no cruzo. Permutar coordenadas de
phi al escribir y al leer solo renombra dimensiones: la
matriz aprende el operador permutado. Correccion de una
cosa, misma puerta: escribir como falcon y leer revuelto
(equivalente a permutar columnas de W, mismos bytes).
Revuelto cayo a 5,83% OOD. Leccion para el MCP en
MCP-PROPUESTA.md.

Limite honesto: el mundo es adyacencia temporal, el
terreno natural de la alineacion; mismo_paso ganaria en
recuerdo clave->valor del mismo paso, tarea no medida
como puerta aqui. Geometria armonica y familia dadas,
forma dada y valores por semilla; techo 100% alcanzado,
sin margen para distinguir variantes Falcon 1/2/3 ni
plasticidad/olvido/repaso por separado. No es Falcon
completo ni lenguaje abierto, y el estado fijo puede
interferir en recuerdo exacto, no medido en esta puerta.
Constante y tabla se construyeron con conteos acumulados
de todo el recorrido; aun asi OOD 0% porque los simbolos
retenidos nunca fueron clave vivida.

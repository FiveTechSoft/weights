# Informe: frontera compilar / escribir pesos / entrenar (2026-12-27)

Lateral 4 de 4 ordenada por Antonio ("Usa agentes y pruebAlo todo"),
sobre arXiv:2612.29121. Fuera de la cadena, ronda 187 intacta, sin
commit ni push, nada encolado. Puerta declarada antes de medir en
PLAN.md, validada con el MCP real por stdio: 17/17
(mcp_validate.json). Mundo compositivo del transpilador a pesos:
(K,S,M) → clase, B permutación oculta, 128 combinaciones, vida 64 /
retenido OOD 64, 200 experiencias, 20 semillas. Coste = tiempo CPU
proxy declarado, no kWh; máquina compartida con las laterales
paralelas, tiempos de entrenamiento muy variables (declarado abajo).

## Veredicto: PARCIAL (5 de 6 cláusulas; falla la 3)

| Brazo | Retenido OOD | Datos | Coste |
|---|---|---|---|
| Compilar ley conocida | **100 %** (mín. 100) | 0 experiencias, 24 bits | 0,88 ms CPU |
| Escribir prior (B=identidad) | 11,3 % | 0 | — |
| Escribir + feedback | **100 %**, B exacta 20/20 | 57 consultas, 3.648 equiv. etiqueta | 73 ms CPU |
| Entrenar estándar (200 exp.) | 4,1 % | 60.000 ejemplos vistos | ~21,6 s CPU* |
| Entrenar 10 % (20 exp.) | 5,7 % | 6.000 ejemplos vistos | ~14,7 s CPU* |
| Constante | 8,1 % | — | — |
| Especificación alterada | 8,4 % | — | — |
| Etiquetas barajadas | 13,1 % | — | — |

\* Media con contención de las laterales paralelas: mín. 0,81 s,
máx. 70,7 s por red. El orden de magnitud frente a compilar (0,88 ms)
no depende de esa varianza; el valor exacto sí, y no se usa como cifra
fina. Descripción que viaja: compilado/escrito 24 bits (materializado
320 pesos no nulos, 2.376 B densos int8); entrenado 408 parámetros.

Cláusulas: 1 compilar ≥90 % y CPU < entrenar/10 ✓; 2 prior <50 % ✓;
3 entrenar-10 % supera al prior en ≥20 puntos ✗ (5,7 % frente a
11,3 %: en este mundo el MLP entrenado memoriza y anti-generaliza,
como en las fases 6-7, así que la dirección de 2612.29121 NO se
reproduce aquí); 4 feedback ≥90 % solo con ≥50 consultas ✓ (57);
5 controles <50 % ✓; secundaria vida compilado 100 % ✓.

## Dónde compilar paga y dónde no

- **Compilar paga cuando la ley se conoce**: 100 % OOD con 0
  experiencias y milisegundos. Es la misma lección de compilar la
  forma (positivo 10/10) y del transpilador a pesos.
- **Escribir sin ley no paga**: el prior da 11,3 %, azar. Sin
  información sobre B no hay símbolo, escriba quien escriba.
- **Escribir con feedback paga aquí solo porque el desconocido es
  pequeño y la forma se dio**: buscar B (8 valores) con exactitud
  agregada lo encuentra exacto en 57 consultas. Eso no es escribir
  pesos de una CNN sin ley: es búsqueda sobre un espacio diminuto
  con la forma compilada de antemano. En 2612.29121 el desconocido
  es la ley entera y el coste explota (3,3-50 kWh, cifras de los
  autores). La frontera medida: el coste del escritor crece con el
  tamaño de lo desconocido, no con el tamaño de la red.
- **Entrenar estándar no paga en este mundo compositivo**: 4,1 %
  OOD con 200 experiencias y 5,7 % con 20; memoriza la vida. Aquí
  entrenar no es el oráculo que gana; lo es solo donde el entrenado
  generaliza (fase 5 iid), no donde compone (fases 6-7).

Regla que queda, medible: declarar siempre qué parte de la ley conoce
el escritor y cuánto cuesta buscar el resto; compilar lo conocido,
elaborar o entrenar lo desconocido según el mundo, y no llamar
"escribir pesos" a una búsqueda disfrazada.

## Límites
Escritor mecánico (prior + hill-climbing), no un LLM; forma/reglas M
dadas a compilador y escritor, desconocido solo B; tiempo CPU proxy
con contención, no energía; mundo fácil para compilar por diseño —
esa es la frontera medida, no una reproducción de HAR.

Siguiente pieza propuesta, sin encolar: barrer el tamaño de lo
desconocido (B de 8 → 16 → 32 valores, o forma parcialmente
desconocida) y medir consultas/coste del feedback hasta cruzar el
coste de entrenar donde el entrenado sí generaliza.

Evidencia: PLAN.md, experiment.py, results.json, mcp_validate.json,
MCP-PROPUESTA.md en este scratch.

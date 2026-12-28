# Lateral vectores + tres puertas (2026-12-28): NEGATIVO x2, fase exacta

Antonio el 2026-12-28 08:00 CET: "intentalo" — unir vectores al
artefacto de tres puertas (256 B, nivel 2 96,9% semilla 7).
Fuera de la cadena, ronda 187 intacta, nada encolado, sin
commit/push. Dos intentos, cada uno con puerta declarada antes y
validada MCP `validate_plan` 17/17 (`mcp_validate.json`,
`mcp_validate2.json`). 20 semillas, medias; retenido OOD nivel 1
parejas nunca vividas, nivel 2 2000 cuádruplas nunca vividas por
semilla, deriva 16 nombres, sonda 600, sin sonda nivel 2 en el
heredero. Evidencia: `experiment.py`/`results.json`,
`experiment2.py`/`results2.json`, `diagnostico.py` (post-hoc).

## Intento 1: embedding espectral genérico — NEGATIVO

Dim8 espectral de la matriz de intercambiabilidad + lecturas
ridge cerradas int8 (1204 B que viajan). Heredero nivel 1 16,7%,
nivel 2 10,4% (azar 8,3%), ciega 10,2%, vectores apagados 8,4%,
barajados 8,3%, constante 8,2%, códigos solos 93,0% (279 B),
rechazo fuera de mundo 100%. Puerta 1/4 cláusulas. Dim8 genérico
trunca los 12 valores: los vectores así escritos no llevan el
símbolo.

## Intento 2: embedding armónico de fase circular — NEGATIVO

Fase por símbolo descubierta de diferencias de clase constantes
ante contextos compartidos + sincronización de fase, E dim8
armónico int8, rotación u_x*u_y^(1+z), prototipos ridge int8,
nivel 2 desde vector de probabilidades (820 B). Heredero nivel 1
57,1%, nivel 2 11,9%, ciega 9,8%, apagados 8,2%, barajados 8,4%,
constante 8,2%, códigos 93,0%, rechazo 100%. Puerta 1/4.

Transcripción exacta semilla 7 (intento 2):
- `(s28,s16,z=0) -> ?` → `clase 11` (verdad: clase 11)
- `(s28,s16,z=1) -> ?` → `clase 4` (verdad: clase 6)
- `(s24,s32,z=0) -> ?` → `clase 2` (verdad: clase 2)
- `((s44,s17,z=0),(s30,s32,z=0)) -> ?` → `clase 4` (verdad: 0)
- `((s45,s10,z=0),(s20,s31,z=0)) -> ?` → `clase 7` (verdad: 9)
- `((s15,s12,z=0),(s17,s4,z=1)) -> ?` → `clase 7` (verdad: 3)
- Deriva: ciega `clase 7` vs heredero `clase 4` (verdad: 0);
  ciega `clase 0` vs heredero `clase 7` (verdad: 9)
- Fuera de mundo 5/5 `RECHAZADO`, cero alucinación.

## Diagnóstico post-hoc (no es puerta ni veredicto)

La fase descubierta es exacta: error medio 0,016° en 20 semillas
(máx 0,053° por semilla). Lo que mata el intento 2 es la lectura:
el origen de fase arbitrario desplaza la fase suma según contexto
—(2+z)*offset— y los prototipos ridge sin offset por z no pueden
separar clases. Con lectura coseno y un offset aprendido por z,
retenido del padre (sin deriva ni nivel 2) da 100,0% en las 20
semillas. Es diagnóstico, no resultado con puerta: herencia con
deriva, nivel 2, bytes y ablación de esa lectura quedan sin medir
bajo puerta.

## Veredicto y siguiente pieza sin encolar

Unir vectores hoy: NEGATIVO en las dos formas probadas; los
códigos solos (93,0%, 279 B) siguen ganando. Lo aprendido es
preciso: el vector debe casar con la simetría del mundo —la fase
circular se descubre exacta sin backprop— y la lectura debe
respetar el origen de fase por contexto. Siguiente pieza
propuesta, sin encolar: intento 3 con puerta propia, prototipos
coseno con offset por z heredados congelados + re-etiquetado de
filas y rollback, misma puerta de umbrales.

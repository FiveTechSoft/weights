# Lateral vectores + offset por z (2026-12-28): POSITIVO 4/4

Antonio el 2026-12-28 08:00 CET: "intentalo" — unir vectores al
artefacto de tres puertas. Intento 3, fuera de la cadena, ronda
187 intacta, nada encolado, sin commit/push. Puerta declarada
antes de medir en `PLAN.md` con las cláusulas exactas de los
intentos 1-2 y validada MCP `validate_plan` 17/17
(`mcp_validate.json`, con `server_info` y `round_status` de
solo lectura: última ronda 187, consistente). 20 semillas,
medias; retenido OOD nivel 1 parejas nunca vividas, nivel 2
2000 cuádruplas nunca vividas por semilla, deriva 16 nombres,
sonda 600, sin sonda nivel 2 en el heredero. Evidencia:
`experiment.py`/`results.json`. Corrida repetida: cifras
idénticas salvo `cpu_seconds` (11,5 s / 11,3 s).

## Artefacto medido

Fase circular descubierta como el intento 2 (diferencias de
clase ante contextos compartidos + sincronización, sin
backprop); viaja solo la primera armónica E dim2 int8.
Lectura coseno con prototipos de clase int8 y un offset
aprendido por contexto z int8, heredados congelados; nivel 2
con la tabla de composición de la tercera puerta aprendida de
la vida nivel 2 del padre sobre clases nivel 1 predichas.
Heredero: solo re-etiqueta filas (media 13,9 filas cambiadas,
rollback 0/20), prototipos/offsets/tabla intactos.

Bytes que viajan: 225 B exactos en toda semilla = cabecera 16
+ E 48x2 int8 y escala 100 + prototipos 12x2 int8 y escala 28
+ offsets 2x2 int8 y escala 8 + tabla 144 entradas a 4 bits 72
+ clase de reserva 1. Misma convención que intentos 1-2 y
códigos: viaja el artefacto del padre, el re-etiquetado es
adaptación local del heredero con su sonda.

## Cifras exactas (medias 20 semillas, nivel 2 retenido OOD)

- Candidato: nivel 1 100,0%, nivel 2 99,90% (mín. semilla
  99,05%), dolores 0,11/100, supervivencia 100%.
- Herencia ciega: 32,76%, supervivencia 0%.
- Vectores apagados: 8,44%. Vectores barajados: 8,45%.
  Constante: 8,25%. Azar 8,33%: la ablación cae al azar.
- Códigos solos: 92,96% (279,3 B medios), supervivencia 100%.
- Rechazo fuera de mundo: 100% (5/5, cero alucinación).
- Tabla nivel 2: 143,95/144 parejas vistas en la vida del
  padre; el 0,10% que falta al candidato es tabla (mayoría
  corrupta por el ruido del 5% o pareja no vista), no nivel 1,
  que es 100,0% en el retenido del heredero.

Puerta: 1) nivel 2 99,90 >= 85 y nivel 1 100,0 >= 90 ✓;
2) heredero >= ciega + 20 (99,90 >= 52,76), dolores 0,11
<= 15, supervivencia 100 >= 90 ✓; 3) barajados 8,45 <= 25,
apagados 8,44 <= 25, candidato >= códigos - 5 (99,90 >=
87,96) ✓; 4) bytes 225 <= 1536, constante 8,25 <= 25, rechazo
100% ✓. POSITIVO 4/4 sin rebajar ningún umbral.

## Atribución honesta: dos cambios frente al intento 2

Frente al intento 2 cambian la lectura nivel 1 (coseno +
offset por z en vez de ridge sin offset) y la composición
nivel 2 (tabla en vez de ridge aditivo sobre probabilidades).
El brazo diagnóstico secundario declarado en el plan separa
ambos: con la lectura coseno+offset nueva pero la composición
aditiva del intento 2, el nivel 2 da 11,29% — la lectura
aditiva es estructuralmente ciega a componer (esperanza
condicional constante dado un solo lado), así que parte del
nivel 2 ~11% de los intentos 1-2 era esa ceguera, no solo la
lectura nivel 1. Lo que los vectores con offset aportan es el
nivel 1 exacto heredable (100,0% tras deriva, frente a 57,1%
del intento 2 y 16,7% del intento 1); lo que la tabla aporta
es componer. Ninguna de las dos piezas sola cruza la puerta.

## Comparación

- Intento 1 (espectral dim8, 1204 B): nivel 1 16,7%, nivel 2
  10,4%, NEGATIVO 1/4.
- Intento 2 (fase armónica dim8 + ridge sin offset, 820 B):
  nivel 1 57,1%, nivel 2 11,9%, NEGATIVO 1/4.
- Intento 3 (fase dim2 + coseno/offset + tabla, 225 B): nivel
  1 100,0%, nivel 2 99,90%, POSITIVO 4/4.
- Códigos solos (tercera puerta): 93,0%, 279 B. El candidato
  los supera en 6,9 puntos con 54 B menos: unir vectores ya
  no pierde lo ganado, lo gana — en este mundo.

## Transcripción exacta semilla 7 (heredero, tras deriva)

- `(s28,s16,z=0) -> ?` → `clase 11` (verdad: clase 11)
- `(s28,s16,z=1) -> ?` → `clase 6` (verdad: clase 6; el
  intento 2 respondía clase 4 aquí)
- `(s24,s32,z=0) -> ?` → `clase 2` (verdad: clase 2)
- `((s44,s17,z=0),(s30,s32,z=0)) -> ?` → `clase 0` (verdad: 0)
- `((s45,s10,z=0),(s20,s31,z=0)) -> ?` → `clase 9` (verdad: 9)
- `((s15,s12,z=0),(s17,s4,z=1)) -> ?` → `clase 3` (verdad: 3;
  el intento 2 respondía clase 7 a esta misma pregunta)
- Deriva: ciega `clase 3` vs heredero `clase 1` (verdad: 1);
  ciega `clase 1` vs heredero `clase 3` (verdad: 3)
- Fuera de mundo 5/5 `RECHAZADO`, cero alucinación.

## Límites sin maquillar

El orden circular de las etiquetas de clase se usa en el
descubrimiento de fase y en los prototipos (ya en el intento
2); la forma factorizada y la rotación u_x*u_y^(1+z) vienen
dadas; la composición la hace una tabla, no los vectores;
deriva de nombres, no de la ley; alias exactos; el vector de
fase es un código suave circular en un mundo hecho a su
medida; dos peldaños no son lenguaje. Lo demostrado es
estrecho y preciso: si el vector casa con la simetría del
mundo y la lectura respeta el origen de fase por contexto, el
símbolo viaja en vectores, se hereda re-etiquetando filas y
compone mejor y en menos bytes que los códigos solos.

## MCP: uso y fricción (sin tocar el repo)

Uso real: `validate_plan` kind='lateral' 17/17 antes de
medir, `server_info` y `round_status` (ronda 187 última,
consistente) como comprobación de solo lectura. Fricción:
con el `python3` del sistema el servidor muere al importar
(`ModuleNotFoundError: mcp`) y el cliente stdio solo ve
`BrokenPipeError`, sin diagnóstico; hay que lanzarlo con el
venv del workspace (`weights-improvement/venv/bin/python`),
que es lo que hace `mcp_validate.py`. Mejora propuesta, no
aplicada: que el arranque falle con un mensaje que nombre el
venv, o un lanzador que lo resuelva. `validate_plan` comprueba
presencia de palabras clave (17/17), no que los umbrales
declarados coincidan con los medidos; eso sigue siendo
responsabilidad del informe.

## Veredicto y siguiente pieza sin encolar

POSITIVO 4/4 con la misma puerta que los dos NEGATIVO: los
vectores unidos al artefacto de tres puertas cruzan, 99,90%
nivel 2 / 100,0% nivel 1 / 225 B, ablación al azar. Siguiente
pieza propuesta, sin encolar: deriva de la ley (que cambie la
composición, no los nombres), prototipos aprendidos sin orden
de etiqueta dado, y llevar la lectura coseno+offset a un
mundo donde la simetría no venga dada — texto con vectores
heredados.

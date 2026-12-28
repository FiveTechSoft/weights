# Lateral modelo algo mayor (2026-12-28): POSITIVO 4/4 a 96/4/nivel 3

Antonio el 2026-12-28 10:07 CET: "Lo probamos en un modelo algo
mayor ?" Escala un paso medido del artefacto tres puertas +
vectores offset (48 símbolos / 2 contextos / nivel 2, 99,90%,
225 B): principal 96 símbolos / 4 contextos / nivel 3, con
curva de vida y estiramiento a 192. Fuera de la cadena, ronda
187 intacta, nada encolado, sin commit/push. Puerta declarada
antes en `PLAN.md`, validada MCP `validate_plan` 17/17
(`mcp_validate.json`, `server_info` y `round_status` solo
lectura: ronda 187 última, consistente). 10 semillas por brazo,
medias; retenido OOD nivel 1 parejas nunca vividas x 4
contextos, nivel 2 y 3 2000 prompts nunca vividos por semilla,
deriva 32 nombres (64 en 192), sin sonda nivel 2/3 en el
heredero. Evidencia `experiment.py`/`results.json`; brazo
principal repetido, determinismo exacto salvo `cpu_seconds`
(71,5 s total).

## Cifras exactas

Principal 96, vida 4800/nivel, sonda 2400, 398 B que viajan:
- Candidato heredero: nivel 1 100,0%, nivel 2 100,0%, nivel 3
  100,0% (mín. semilla 100,0%), dolores 0, supervivencia 100%.
- Herencia ciega nivel 3: 19,43%. Apagados 8,30%, barajados
  8,08%, constante 8,19% (azar 8,33%): ablación al azar.
- Códigos solos: nivel 3 99,74%, 496 B, 12 códigos. El
  candidato gana 0,26 puntos con 98 B menos.
- Tabla plana nivel 1: 18432 B analíticos frente a 398 B; la
  plana nivel 3 sería (96x96x4)^4 prompts —el PLAN escribió
  ^2, subestimaba; corregido aquí— y en retenido nunca visto
  responde reserva, es decir el brazo constante 8,19%.
- Rechazo fuera de mundo 5/5, cero alucinación. Rollback 0/10,
  filas re-etiquetadas media 28,5, tablas 144/144 parejas.

Puerta: 1) 100/100/100 >= 85/85/90 ✓; 2) 100 >= 19,43+20,
dolores 0 <= 15, supervivencia 100 >= 90 ✓; 3) barajados
8,08 y apagados 8,30 <= 25, candidato >= códigos-5 ✓;
4) 398 <= 1536, constante 8,19 <= 25, rechazo 100% ✓.
POSITIVO 4/4 sin mover umbrales.

## Curva de vida: dónde rompe

- Vida media 96 (2400/nivel, sonda 1200): candidato también
  100,0/100,0/100,0%, 398 B, supervivencia 100%, y cumpliría
  la misma puerta 4/4. No hacía falta escalar la vida x4: con
  x2 respecto al modelo de 48 basta a esta escala. Aquí los
  códigos solos se desploman: nivel 3 14,35%, 48,3 códigos,
  4903 B —sin contextos compartidos suficientes no fusionan
  alias— mientras la fase sí se descubre (grafo alcanza
  100% de símbolos, 2695 aristas). Los vectores pagan sobre
  todo cuando la vida escasea.
- Vida misma 96 (1200/nivel y sonda 600, la vida absoluta del
  modelo de 48): ROMPE. Nivel 1 27,69%, nivel 2 12,54%,
  nivel 3 8,70% (azar), supervivencia 0%. Causa medida: el
  grafo de diferencias de fase solo alcanza 15,6% de símbolos
  (127 aristas frente a 2695 con vida media); sin grafo no hay
  fase que sincronizar. Rollback 3/10. El umbral de vida a
  96/4 está entre 1200 y 2400 por nivel; no se ha afinado más.
- Estiramiento 192 (16 alias/valor, vida 14400/nivel, sonda
  4800, deriva 64, 590 B): candidato 100,0/100,0/100,0%,
  ciega 19,28%, ablación al azar, cumpliría la puerta 4/4.
  Honestidad de bytes: aquí códigos solos también dan 100,0%
  con 544 B, 46 B menos que los vectores —el mapa de códigos
  crece 0,5 B/símbolo y E 2 B/símbolo; con vida abundante y
  muchos símbolos, códigos gana en bytes; vectores gana en
  vida escasa y a 96—.

Espacio de prompts: nivel 1 principal 36864 (x8 frente a
4608 del modelo de 48); nivel 3 compone 4 hojas sobre ese
espacio, respondido exacto en retenido nunca vivido con
398 B que viajan.

## Transcripción exacta semilla 7 (heredero principal, tras deriva)

- `(s21,s95,z=0) -> ?` → `clase 6` ✓; `z=1` → `clase 7` ✓;
  `z=2` → `clase 8` ✓ (pareja nunca vivida, 4 contextos)
- `((s88,s71,z=2),(s27,s40,z=0)) -> ?` → `clase 2` ✓ nivel 2
- `(((s9,s91,z=0),(s91,s58,z=1)),((s47,s92,z=2),(s81,s59,z=2))) -> ?`
  → `clase 2` ✓ nivel 3 compuesto
- `(((s85,s22,z=1),(s48,s16,z=2)),((s5,s77,z=3),(s93,s68,z=0))) -> ?`
  → `clase 3` ✓ nivel 3 con z=3
- Deriva nivel 3: ciega `clase 4` vs heredero `clase 6` ✓;
  ciega `clase 7` vs heredero `clase 1` ✓
- Fuera de mundo 5/5 `RECHAZADO`, cero alucinación.

## Límites sin maquillar

Mismos que el intento 3, no curados por escalar: orden
circular de etiquetas usado en descubrimiento y prototipos,
forma factorizada y rotación u_x*u_y^(1+z) dadas, composición
por tablas heredadas no vectorial, deriva de nombres no de
ley, alias exactos, mundo hecho a la medida de la simetría
circular, tres peldaños no son lenguaje, supervivencia
derivada. La vida necesaria crece con símbolos x contextos:
a vida absoluta constante el descubrimiento de fase se
fragmenta y todo cae al azar. Lo demostrado: el método escala
x2 símbolos, x2 contextos y un peldaño más sin perder exactitud
si la vida por nivel al menos se duplica, y a 192 también
aguanta con vida abundante; el cuello al escalar no es la
lectura ni la composición, es el grafo que descubre la fase.

## MCP: uso y fricción

Uso real: `validate_plan` kind='lateral' 17/17 antes de medir,
`server_info`, `round_status` (187 consistente). Fricción ya
conocida y repetida: el servidor exige el venv del workspace;
con python3 del sistema muere al importar sin diagnóstico
visible al cliente. Sin tocar el repo; mejora propuesta sigue
siendo lanzador que resuelva el venv o error que lo nombre.

## Veredicto y siguiente pieza sin encolar

POSITIVO 4/4 en el brazo principal y también en vida media y
estiramiento 192 con los mismos umbrales; NEGATIVO en vida
misma, con causa medida en el grafo de fase. Siguiente pieza
propuesta, sin encolar: descubrimiento de fase con grafo ralo
(umbral de contextos compartidos adaptativo o diferencias
ponderadas sin mínimo duro) para bajar la vida necesaria;
deriva de la ley; y mundo donde la simetría no venga dada.

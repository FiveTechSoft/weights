# Lateral anotar la duda (2026-12-26), puerta declarada antes de medir

Orden de Antonio 2026-12-26: «Pues sigue, no te detengas, lanza agentes,
pero yo creo que estamos cerca y creo que ya casi tenemos todos los
ingredientes para conseguirlo». Pieza de este agente: ANOTAR LA DUDA,
inferencia cuando la ambigüedad es invisible, eje
experiencias x ambigüedad con inferencia más fuerte. Fuera de la
cadena, sin tocar la cadena ni la ronda 187, sin commit ni push
(sin_push), nada encolado (nada_encolado), repo weights intacto.
MCP real del repo (engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir; propuesta de mejora en
MCP-PROPUESTA.md si el uso revela algo. Checkpoint: results.json.

Hereda de lateral-elaboracion-simbolica (POSITIVO 9/9) y de
lateral-alias-parciales (PARCIAL): 48 símbolos, valor primario oculto
Z12 (4 alias/valor), valor secundario oculto distinto por símbolo,
clase suma mod 12 sin dar la ley, ruido de resultado 5% en vida,
held-out OOD 576 parejas (25%) nunca vividas, 20 semillas, misma vida
para todos los brazos por semilla, nivel y celda. Cifras previas a
1200 experiencias: L1 q=0,10 techo oráculo 81,1%, símbolo duro 55,5%,
suave 63,8% (mín 20,2%); L2 q=0,25 techo 56,8%, duro 11,0%, suave
12,7% (azar); C2 remapeo completo por contexto suave+contexto 85,6%
(mín 55,8%, óptimos locales EM), estructura dada 99,7%; bytes suave
624 sin contexto / 720 con contexto.

## Pregunta

¿La anotación que guarda la duda (distribución sobre códigos, decidir
tarde) con inferencia más fuerte y/o más vida se acerca al techo
oráculo donde hoy colapsamos, y cruza 90% en remapeo completo C2 a
igual bytes? Ablación declarada para separar qué compra la inferencia
a igual vida de qué compra la vida larga con inferencia base.

## Celdas: eje experiencias x ambigüedad (declarado antes de medir)

Niveles heredados sin cambios: Q10 alias parcial no observable q=0,10
por posición y encuentro; Q25 q=0,25; C2 contexto observable z en
{0,1}, los 48 símbolos usan valor secundario si z=1 (remapeo
completo, determinista dado z). Vida anidada por semilla y nivel: se
genera la corriente máxima de 19200 experiencias con la misma
secuencia de la lateral anterior (las primeras 1200 reproducen su
vida) y cada celda usa el prefijo de 1200 / 4800 / 19200
experiencias. Celdas: Q10, Q25 y C2 cruzados con 1200, 4800 y 19200
(9 celdas), 20 semillas. Held-out OOD: las mismas 576 parejas nunca
vividas; en C2 cada pareja en ambos contextos (1152 encuentros,
evaluación limpia); en niveles q accuracy esperada exacta sobre la
distribución verdadera de clase (sin ruido de evaluación) y techo
oráculo = clase modal conociendo primarios, secundarios y q.
Dolores/100 = 100*(1-accuracy), métrica secundaria con umbral en la
puerta. Azar = 1/12 = 8,3%. Bytes que viajan <= 4096 para el
candidato, contados del artefacto empaquetado real declarado por
brazo, en cada celda (no solo en la favorable).

## Brazos de comparación

- A tabla: pareja -> clase por mayoría de lo vivido, ignorando
  contexto; pareja nunca vivida -> mayoría global. Artefacto:
  entradas únicas vividas x 2 bytes + cabecera 16. Base concreta.
- B3 símbolo duro anterior sin cambios: agrupa por
  intercambiabilidad (filas >=70% en >=3 compañeros, cierre
  transitivo), tabla código x código por mayoría, ignora contexto.
- B4 suave anterior sin cambios (base de inferencia): códigos
  probabilísticos EM, P(clase|x,y,z) = sum_{a,b} p(a|x,z) p(b|y,z)
  T[a,b,clase], capacidad K=16, inicialización por agrupación de
  filas umbral 25% (contexto 0) más 2 reinicios aleatorios, selección
  por verosimilitud de la vida, artefacto top-2 cuantizado 4 bits
  (624 B sin contexto, 720 B con contexto), predicción solo desde el
  artefacto.
- B5 candidato anotar-la-duda, inferencia más fuerte declarada:
  mismo modelo, misma capacidad K=16 y mismo artefacto top-2
  cuantizado que B4 (mismos bytes), sin ley ni alias ni secundarios
  ni q dados al aprendiz. Cambia solo la inferencia:
  (a) 20 reinicios en lote: agrupación de filas por contexto por
      separado con umbrales 0,25/0,40/0,55; agrupación espectral de
      perfiles de símbolo (similitud coseno de perfiles
      pareja-clase por contexto, embedding SVD, k-means determinista
      con semillas declaradas, asignación suave); reinicios
      aleatorios Dirichlet alfa 0,15/0,3/0,7 con semillas declaradas;
      perturbaciones de la inicialización estructurada;
  (b) alineación de etiquetas entre contextos en las
      inicializaciones estructuradas: búsqueda local determinista de
      intercambios de etiqueta en z=1 que maximiza la
      verosimilitud de la vida con asignaciones duras y tabla
      reestimada (solo datos de vida);
  (c) recocido determinista en el EM (DAEM, posterior templado):
      beta que sube de 0,85 a 1,0 en las primeras 50 iteraciones
      (anotación blanda al principio, decidir tarde) y prior de
      suavizado que baja de 0,2 a 0,02; poda progresiva de
      reinicios por verosimilitud de la vida (a 10 en la iteración
      10 y a 6 en la 25) y sigue EM estándar hasta convergencia
      (máx. 300 iteraciones, tolerancia 1e-5 relativa; aritmética
      float32 en candidato y base, mismo algoritmo e
      inicializaciones de la base anterior).
      Enmienda de instrumento antes de medir, sin ver held-out: la
      primera versión con beta desde 0,6 colapsaba a uniforme en la
      verosimilitud de vida (beta crítico medido ~0,7) y el coste
      CPU superaba el presupuesto; puerta y celdas sin cambios.
  (d) selección del reinicio por verosimilitud de la vida completa
      (nunca held-out), y un ciclo extra declarado de alineación de
      etiquetas + re-EM sobre el mejor reinicio en niveles con
      contexto, aceptado solo si mejora la verosimilitud de la vida.
  Estructura de arquitectura dada y declarada: forma factorizada
  código-pareja, capacidad K=16, contexto observable puede cambiar
  la asignación, artefacto top-2. No es trampa en el sentido de
  Antonio porque códigos, pesos, tabla y alineación se descubren de
  la experiencia; hiperparámetros declarados aquí, selección solo
  con vida, nunca con held-out.
- constante: control constante, clase mayoritaria de la vida.
- revuelto: control revuelto/shuffled (control_revuelto), B5 con las
  clases de la vida barajadas entre experiencias, en Q10-4800 y
  C2-1200.
- pieza apagada: elaboración apagada reproduce A cifra a cifra en
  cada celda y semilla (misma tabla, mismo artefacto, misma
  accuracy).
- estructura dada / techo oráculo: en C2 códigos = valor verdadero en
  ese contexto, tabla aprendida de la misma vida; en niveles q techo
  modal con primarios, secundarios y q conocidos. Separa «elaborar»
  de «recibir el símbolo» y fija el techo alcanzable.

Ablación declarada: B5 vs B4 a igual vida en cada celda (qué compra
la inferencia); B4 a 4800/19200 vs B4 a 1200 (qué compra la vida con
inferencia base); curva completa experiencias x q y C2, no un punto;
media y mínimo por semilla en cada celda (optimización no convexa).

## Puerta (declarada antes de medir, no se mueve)

POSITIVO si todo, en media de 20 semillas salvo mínimo declarado,
umbral numérico en cada cláusula:
1. Q10 con 4800 experiencias: B5 >= techo oráculo - 5 puntos.
2. Q25 con 19200 experiencias: B5 >= techo oráculo - 7 puntos y
   B5 >= B4 de la misma celda + 10 puntos.
3. C2 con 1200 experiencias: B5 >= 90% media, mínimo por semilla
   >= 70%, dolores <= 10/100 (métrica secundaria con umbral).
4. La inferencia compra a igual vida: B5-1200 >= B4-1200 + 8 puntos
   en Q10, o B5-1200 >= B4-1200 + 5 puntos en C2 (al menos una; se
   reportan ambas y la ablación vida larga con B4).
5. Bytes que viajan de B5 <= 4096 y <= bytes de A / 2 en todas las
   celdas; dolores de B5 <= dolores del techo + 7 en Q10-4800 y
   Q25-19200.
6. Controles: constante <= 25% en todas las celdas, revuelto B5
   <= 25% en Q10-4800 y C2-1200, pieza apagada = A cifra a cifra en
   todas las celdas y semillas, estructura dada >= 90% en C2 en las
   tres vidas.
PARCIAL si no POSITIVO pero B5 degrada con gracia en parte: C2-1200
>= 90% media, o Q10-4800 >= techo - 10 puntos, o Q25-19200 >= techo
- 15 puntos, con controles de la cláusula 6 en verde.
NEGATIVO en otro caso. Veredicto honesto según la puerta literal
(veredicto); parada declarada (parada): no se ajustan umbrales,
reinicios, recocido, K=16, top-2, niveles ni vidas tras ver
resultados; incidentes se declaran. Presupuesto CPU declarado:
minutos razonables, objetivo < 20 min; si se supera se declara como
incidente y se reporta lo medido sin mover la puerta. Riesgos:
óptimos locales EM persisten pese a reinicios/recocido; selección por
verosimilitud de vida puede preferir fragmentación a 1200
experiencias; la forma factorizada código-pareja sigue siendo sesgo
de arquitectura que encaja con el mundo; contexto como bit limpio y
un único secundario por símbolo, lejos del lenguaje; coste CPU de la
inferencia fuerte no se cobra en experiencias y se reporta aparte;
el techo en q baja por ambigüedad irreducible, no por fallo del
aprendiz.

## Límites declarados de antemano

No demuestra lenguaje ni escala. Demuestra, si cruza, cuánta vida o
qué inferencia necesita el símbolo suave para acercarse al techo con
ambigüedad invisible y cruzar C2 a igual bytes, y si lo compra la
inferencia o solo la vida. Siguiente pieza se propone sin encolar
nada en la cadena.

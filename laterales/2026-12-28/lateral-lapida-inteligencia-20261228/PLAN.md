# Lateral inteligencia de la lápida — puerta antes de medir (2026-12-28)

Pregunta de Antonio: cuánta «inteligencia» hay en el dibujo, comparable
con qué, qué texto tendría cantidad similar. Fuera de cadena, ronda 187
intacta, sin tocar la ronda en curso ni la cadena, nada encolado, sin
commit ni push. Base: informes gráfico y
libro 2026-12-28 (reconstrucción p. 67, no la piedra).

## Métrica (la nuestra)
Inteligencia de forma = compresión con deducción: bytes de descripción
del programa que genera la figura (parámetros: losa, radios 240/205 con
cadenas ÷√2, estrella {12/5}, cuadrado 230, círculos r=50, letras
Alef/Mem/Shin + sur vacío, prolongaciones) frente a lo deducible sin
ver (radios, vértices, intersecciones, orientación predichos exactos).

## Brazos de comparación
- Brazo forma: programa generador compacto en Python, bytes contados.
- Brazo control revuelto: dibujo aleatorio con mismos trazos/conteos
  (mismos segmentos y círculos, posiciones al azar): su descripción
  honesta es la tabla de coordenadas, sin atajo.
- Brazo control constante / baseline: tabla de coordenadas de la propia
  lápida (todo punto guardado, nada deducido) y baseline simétrico
  genérico (rosetón {12/5} sin letras: qué parte es genérica).
- Medida en retenido: puntos/radios no escritos en el programa y
  predichos por él (intersecciones de cuerdas, radios ÷√2, orientación);
  acierto exacto dentro de 1 mm cuenta, elegido antes de medir.

## Puerta
- POSITIVO (forma que paga): compresión forma vs tabla ≥ 10× y
  ≥ 90% de lo retenido deducido exacto, y el control revuelto no
  comprime (≤ 1,5×).
- PARCIAL: comprime ≥ 3× pero lo deducible es solo lo genérico
  simétrico, o acierto retenido 50–90%.
- NEGATIVO: compresión < 3× o el aleatorio comprime igual.
- Métrica secundaria: bits por deducción y equivalencia textual
  (palabras con misma descripción/deducción), analogía declarada.
- Presupuesto de bytes: programa forma < 4096 bytes; artefacto de
  resultados < 4096 bytes.
- Riesgos: confundir compresión con inteligencia general; parámetros
  elegidos a posteriori; reconstrucción del libro ≠ piedra; comparar
  bytes entre dominios distintos sin declarar la analogía.
- Parada: si el programa necesita > 4096 bytes, se declara NEGATIVO
  de economía y se reporta el tamaño real.
- Checkpoint: resultados.json reanudable con conteos.
- MCP: validate_plan (kind lateral) + round_status usados de verdad;
  mejora propuesta en el informe si el uso revela hueco.

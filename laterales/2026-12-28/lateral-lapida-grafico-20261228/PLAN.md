# Lateral gráfico lápida de Arjona — puerta antes de medir (2026-12-28)

Pregunta de Antonio: ¿se pueden deducir conclusiones que no estén en el
libro revisando el gráfico de la lápida? Fuera de la cadena, sin tocar la
ronda 187, nada encolado, sin commit ni push. Texto protegido: citas
breves solo; extracción en /tmp para medir, nada volcado.

## Brazos de comparación
- Brazo gráfico: reconstrucción medida del grabado (dodecágono estrellado,
  círculos, cuadrados, letras Alef/Mem/Shin según descripción) y de las
  superposiciones de los autores (10 sefirot, 22/32 senderos) declarando
  qué es medido y qué es lectura de los autores.
- Brazo control revuelto: geometría barajada/aleatoria con mismos conteos
  (mismos nodos, aristas, radios, letras permutadas), 10.000 sorteos.
- Brazo control constante / baseline: conteos que cualquier figura
  simétrica de 12 lados produce por construcción (baseline combinatorio).
- Medida en retenido: conclusiones candidatas fijadas antes de mirar el
  control; una conclusión solo cuenta si sobrevive al control revuelto
  (retenido = no elegida a posteriori entre muchas).

## Puerta
- POSITIVO (deducción nueva real): ≥ 1 conclusión no declarada en el libro
  que (i) se siga de la geometría medida, (ii) tenga p < 0,01 frente al
  control barajado con mismos conteos, y (iii) no la produzca el baseline
  simétrico genérico.
- PARCIAL: deducciones geométricas reales pero ya implícitas en la
  construcción (simetría, conteos forzados) o ya en el libro.
- NEGATIVO: toda conclusión «nueva» aparece igual en el control barajado
  o exige elegir a posteriori entre ≥ 20 lecturas posibles (pareidolia).
- Métrica secundaria: correlación entre «significado» asignado y posición;
  umbral correlación ≥ 0,8 para contar como codificación.
- Presupuesto de bytes: bytes leídos/contados del PDF declarados; el
  artefacto de conclusiones viaja en < 4096 bytes.
- Riesgos: OCR pobre, escaneo a dos páginas, gráfico no medible con
  precisión, lecturas de autores confundidas con el grabado, selección
  a posteriori entre muchas superposiciones (32 lecturas en el libro).
- Parada: si el gráfico no es medible en el escaneo, se declara y se mide
  solo la combinatoria descrita; negativa si nada supera el control.
- Checkpoint: resultados.json reanudable con sorteos y conteos.
- MCP: validate_plan (kind lateral) + round_status usados de verdad;
  mejora propuesta en el informe si el uso revela hueco.

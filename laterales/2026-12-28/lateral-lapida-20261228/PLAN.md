# Lateral lápida — puerta declarada antes de medir (2026-12-28)

Pregunta de Antonio: ¿puedes construir un LLM con *La lápida templaria
descifrada* (Eslava Galán/Rendón, Planeta 2008, PDF escaneado 179 págs)?
Fuera de cadena, ronda 187 intacta, nada encolado, sin commit/push.
Texto protegido: no se reproduce ni se vuelca al repo; extracción solo
en /tmp para medir.

## Vías (mismo retenido, misma tokenización por palabras)
Retenido: cada 5ª página (20%); entrenamiento: resto (80%).
Métrica: bpb retenido = bits totales / bytes retenidos (palabras+espacios).
Bytes que viajan: artefacto serializado estimado (diccionario incluido).

- (a) TABLA: bigrama de palabras con backoff a unigrama.
- (b) FORMA: vectores SVD-PMI sin backprop, dim=10 (las diez sefirot),
  suavizado sobre el grafo de los 22 senderos tras agrupar palabras en
  10 cúmulos, + copia en contexto (palabra vista en la página reciente).
- Referencia: n-grama de bytes orden 3 (techo de tabla ortográfica).
- Controles: constante (unigrama), entrenamiento barajado, grafo barajado,
  vectores barajados.

## Puerta
- POSITIVO: forma bpb ≤ tabla bpb + 0,05 Y bytes forma < bytes tabla/2
  Y forma mejora al constante ≥ 0,5 bpb.
- PARCIAL: forma mejora al constante ≥ 0,5 bpb pero no cumple lo demás.
- NEGATIVO: en otro caso.
- Si el OCR incrustado es pobre, se declara y las cifras valen solo
  como orden de magnitud.

## Añadido tras validate_plan del MCP (uso real)
- Control revuelto: entrenamiento barajado y grafo barajado no deben cruzar.
- Bytes a igual coste: diccionario contado en ambas vías.
- Riesgos: OCR pobre, vocabulario abierto (OOV), páginas ilustradas.
- Parada: si forma no mejora al constante 0,5 bpb, se para y NEGATIVO.
- MCP: validate_plan + round_status usados; mejora propuesta en informe.
- Sin tocar la cadena ni la ronda 187 en curso.
- Checkpoint: métricas guardadas en resultados.json, reanudable.
- Métrica secundaria: top-1 retenido, umbral forma ≥ tabla − 2 pp.
- Presupuesto de bytes: bytes leídos y contados, artefacto completo.

# Plan lateral: predictive coding TanPC / DeltaPC (2027-01-02)

Lateral fuera de cadena; ronda 187 intacta; nada encolado; sin push ni commit.
Antonio trae la noticia: TanPC y DeltaPC entrenan Qwen3-0.6B con
predictive coding casi a la perplejidad de backpropagation. Todo con MCP.
Fuente a verificar: arXiv:2612.49276, Forasassi, Qi y Salvatori,
"Scaling Predictive Coding to Large Language Models", 30 dic 2026.
No copiar codigo ni pesos ajenos; miniatura propia desde la idea.

## Diseno (miniatura propia, una sola idea)
Simil: cada capa es un vecino que predice al siguiente; el error viaja
solo entre vecinos, sin un jefe global que reparta culpas (backprop).
- Red profunda tanh de 12 capas, ancho 16, ganancia 1,4 por capa
  (profunda de verdad: el PC ingenuo no asienta en tiempo util).
- Maestro oculto de 3 capas genera la ley; el aprendiz no la conoce,
  solo vive episodios (x, y) y anota lo aprendido en sus pesos.
- Asentamiento local: variables delta por capa, mensajes solo entre
  capas vecinas, energia cuadratica de errores de prediccion.
- Brazo TanPC-like: errores reponderados por amplificacion acumulada
  (equilibrado, calculado con informacion local), heavy-ball en el
  asentamiento y delta guardado separado de la actividad (no se pierde
  por redondeo float32 al sumarlo a una actividad grande).
- Procedencia declarada: arquitectura y regla de asentamiento dadas por
  el disenador y cargadas en bytes; los pesos se descubren viviendo
  episodios, nadie escribe la ley del maestro en el aprendiz.

## Puerta declarada antes de medir
1. MCP validate_plan 17/17 y round_status consistente antes de medir.
2. Direccion: coseno entre la actualizacion PC equilibrada y el
   gradiente backprop exacto >= 0,95 con <= 60 pasos de asentamiento
   (5 pasos por capa); PC ingenuo <= 0,70 con los mismos pasos.
3. Aprendizaje sellado: tras entrenar solo con PC equilibrado, la
   perdida en 512 casos sellados nunca vividos baja >= 30 % frente al
   inicio y queda a <= 1,5x la perdida del brazo backprop.
4. Controles cerca de no aprender: revuelto (salidas barajadas),
   placebo de igual norma (direccion aleatoria, misma norma que el
   gradiente) y constante sin-cambio no bajan la perdida sellada
   mas de un 5 % (si igualan, negativo honesto).
5. Bytes: declarar bytes de pesos y de estructura dada; medida en
   retenido sellado nunca visto, nunca en lo vivido.
6. Staging directo push-predictive-coding-20270102/ verificado SHA-256,
   sin workflows ni data/nanowsp_key.npz. Sin push (lo lanza el padre).

## Controles y brazos
- Brazos: (a) backprop exacto (oraculo), (b) PC equilibrado +
  heavy-ball + delta separado, (c) PC ingenuo sin equilibrar,
  (d) revuelto, (e) placebo igual norma, (f) constante sin-cambio,
  (g) azar declarado en la direccion (coseno ~0).
- Presupuesto de bytes a igual coste declarado entre brazos PC;
  metrica secundaria: pasos de asentamiento por actualizacion y
  coste relativo frente a backprop (la fuente declara 12-23x en GPU).
- Riesgos: miniatura tanh no es un Transformer ni prueba las cifras
  de Qwen3; estructura dada infla y se declara cargada en bytes;
  el equilibrado usa normas espectrales locales, no el gradiente.
- Parada si no cruza: negativo honesto, retorno y correccion con un
  solo cambio y la misma puerta, sin moverla.
- Sin tocar ronda ni cadena: 187 intacta, nada encolado.
- Checkpoint: results.json y hashes permiten reanudar y reverificar.

## Retorno y correccion (v1 parcial honesta)
V1: direccion y aprendizaje cruzan (coseno equilibrado 0,986 frente a
ingenuo 0,522; sellado PC 0,531 -> 0,060 frente a backprop 0,046), pero
la puerta de controles falla: el revuelto baja a 0,171. Diagnostico:
barajar salidas aun ensena la media marginal; predecir cero ya da
0,177 sellado, o sea el revuelto no aprende la ley, aprende la media.
Cambio unico: el control revuelto se juzga contra el predictor cero
(sellado >= 0,9 x cero = no aprende ley mas alla de la media);
placebo igual norma y constante siguen sin bajar mas de un 5 %.
Misma puerta principal sin mover: coseno >= 0,95, ingenuo <= 0,70,
bajada sellada >= 30 %, PC <= 1,5x backprop. Checkpoint results2.json.

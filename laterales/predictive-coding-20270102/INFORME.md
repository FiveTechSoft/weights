# Predictive coding TanPC / DeltaPC (2027-01-02)

Lateral fuera de cadena, todo con MCP (`validate_plan` 17/17 antes de
medir y tras la correccion; `validate_syntax` PASS sobre
`predictive_coding.wspl`; `round_status` consistente, siguiente 188).
Ronda 187 intacta, nada encolado, sin push ni commit.

## Fuente verificada
- Matteo Forasassi, Chang Qi y Tommaso Salvatori, "Scaling Predictive
  Coding to Large Language Models", arXiv:2612.49276v1, 30 dic 2026.
  Preprint, sin revision por pares todavia.
- La noticia que trae Antonio es fiel a las cifras de los autores:
  Qwen3-0.6B (28 bloques, 596 M parametros) preentrenado en 1B tokens
  de FineWeb-Edu: perplejidad validacion backprop 26,38, TanPC 26,49,
  DeltaPC 26,69. ViT-Ti/16 en ImageNet: 62,48 % backprop, 62,71 %
  TanPC, 62,64 % DeltaPC. Coseno actualizacion/gradiente > 0,99999
  al final; asentamiento 84-92 pasos por actualizacion.
- Las tres ideas: (i) reponderar el error de cada capa por su
  amplificacion acumulada no cambia la actualizacion en equilibrio y
  acota el condicionamiento; (ii) heavy-ball hace los pasos lineales
  en profundidad; (iii) guardar la respuesta al empujon (delta)
  separada de la actividad evita perderla por redondeo float32:
  TanPC contra copia congelada (exacto), DeltaPC online sin copia.
- Limites que la noticia suaviza: en GPU cuesta 11,9x (TanPC) y 22,7x
  (DeltaPC) el tiempo de backprop, 34,2x/59,2x en FLOPs; 1B tokens es
  el primer tramo de un plan de 25.431 pasos (vieron 10.173); sin
  dispersion entre semillas en las corridas grandes; tope de valor
  singular 8 en todas las matrices (cuesta ~2 puntos de perplejidad
  en ablacion backprop); lo analogico/asincrono/3 bits es simulacion
  de un modelo de 6 bloques, no hardware fisico.
- Lectura: no rompe el monopolio hoy en GPU; si demuestra que una
  regla local sin backprop global alcanza calidad backprop en un
  Transformer util. Para WSPLang/seed es oro: aprender con error local
  entre vecinos, sin jefe global, y el delta separado es primo de
  nuestro preview-before-write y de escribir solo lo que cambia.

## Miniatura propia (una idea: asentamiento local equilibrado)
Simil: cada capa es un vecino que predice al siguiente; el error viaja
solo entre vecinos. Red tanh 12 capas, ancho 16, ganancia 1,4; maestro
oculto de 3 capas; el aprendiz solo vive episodios (x, y).
- V1 PARCIAL honesta: direccion y aprendizaje cruzan, pero el control
  revuelto baja sellado 0,531 -> 0,171 y rompe la puerta de controles.
  Diagnostico: barajar salidas ensena la media marginal (predecir cero
  ya da 0,177), no la ley.
- Retorno y correccion, un cambio: revuelto juzgado contra el
  predictor cero; puerta principal sin mover. MCP 17/17 otra vez.
- V2 POSITIVA (mediana 5 semillas, 60 pasos de asentamiento):
  coseno PC equilibrado vs gradiente exacto **0,986** (puerta 0,95),
  PC ingenuo 0,522, equilibrado sin heavy-ball 0,810.
  Delta separado con empujon minusculo (beta 1e-6): 0,986; delta
  sumado a la actividad en float32: **0,370** (el redondeo se lo come,
  como dice el paper).
- Aprendizaje sellado (512 casos nunca vividos, 150 pasos): PC
  equilibrado 0,531 -> **0,060** (-89 %), backprop 0,046 (PC a 1,32x),
  PC ingenuo 0,078, revuelto 0,171 (= media, cero da 0,177), placebo
  igual norma 0,672, constante 0,531.
- Bytes: pesos int8 3.264 B; estructura dada declarada 96 B (pi por
  capa). Arquitectura y regla dadas; la ley se descubre viviendo.

## Limites
Miniatura tanh en arnes Python, no Transformer ni prueba las cifras de
Qwen3; el .wspl declara y protege, no asienta. El PC ingenuo tambien
aprende algo aqui (0,078): la ventaja del equilibrado es direccion y
velocidad de asentamiento, no magia. Siguiente candidato con puerta,
sin encolar: asentamiento local en la semilla nanoWSP (error entre
vecinos sustituyendo la busqueda global) sellado contra revuelto y
placebo igual norma; y DeltaPC online sin copia congelada en la misma
miniatura.

Staging: push-predictive-coding-20270102/
(laterales/predictive-coding-20270102/), verificado SHA-256, sin push.

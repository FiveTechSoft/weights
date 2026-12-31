# Corrección 1 (retorno y corrección)

Principal NEGATIVA honesta: reducción sellada 41,6 % frente a
puerta 50 %; controles global −22,0 %, revuelto −22,5 %,
placebo −373 %, constante −329 %; centroide 1,30 px; solo
enc2/enc3/mu cambiados, decodificador byte-idéntico.
validate_plan MCP 17/17 antes de medir, puerta sin mover,
lateral fuera de cadena, ronda 187 intacta, nada encolado,
sin push, controles revuelto/constante a igual coste en bytes.

Diagnóstico: el techo es la reconstrucción del propio dibujo
(MSE 0,017 frente a base 0,0515 = techo 66,9 %); el VAE de
500 pasos está infraentrenado. Un solo cambio: entrenar el
VAE oráculo 1500 pasos (misma arquitectura, mismas semillas,
mismo ajuste cerrado, lambda solo en dev, retenido OOD sellado
de 60 escenas, checkpoint guardado, presupuesto de bytes
32256 fp16, riesgos declarados en PLAN.md, parada tras
corrección 2, métrica secundaria centroide <= 1,5 px,
veredicto honesto, brazos alineado/global/revuelto/placebo/
constante, umbral numérico 50 % sin mover).
Sin tocar la cadena ni la ronda en curso.

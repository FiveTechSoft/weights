# Corrección 2 (retorno y corrección)

Corrección 1 NEGATIVA honesta: 45,4 % sellado frente a puerta
50 % (techo de reconstrucción ya 93 %); controles global
−57,5 %, revuelto −56,9 %, placebo −551 %, constante −450 %;
centroide 0,71 px. validate_plan MCP 17/17, puerta sin mover,
lateral fuera de cadena, ronda 187 intacta, nada encolado,
sin push, controles revuelto/constante a igual coste en bytes,
retenido OOD sellado 60 escenas, checkpoint del VAE guardado,
presupuesto de bytes declarado, riesgos en PLAN.md, parada:
si no cruza, veredicto negativo honesto final de esta pieza,
métrica secundaria centroide <= 1,5 px, brazos alineado/
global/revuelto/placebo/constante, umbral numérico 50 %.
Sin tocar la cadena ni la ronda en curso.

Un solo cambio: editar también enc1, es decir el encoder
convolucional completo (enc1/enc2/enc3/mu), como wspx tocó
seis tensores del encoder y no solo los últimos. Todo lo
demás idéntico: VAE 1500 pasos, lambda solo en dev, sellado
nunca usado para elegir nada.

# Corrección 3 (retorno y corrección, estrategia de Antonio)

Corrección 2 NEGATIVA: 44,5 % (enc1 no ayuda). Retorno al
mejor punto, corrección 1 (45,4 %, enc2/enc3/mu, VAE 1500
pasos). Puerta sin mover: reducción sellada >= 50 %, superar
controles en >= 20 puntos, centroide <= 1,5 px, solo encoder
conv, decodificador byte-idéntico. validate_plan MCP 17/17
antes de medir, lateral fuera de cadena, ronda 187 intacta,
nada encolado, sin push, controles revuelto/constante a igual
coste en bytes (32256 fp16), retenido OOD sellado 60 escenas,
checkpoint guardado, presupuesto de bytes declarado, riesgos
en PLAN.md, parada tras esta corrección con veredicto honesto,
métrica secundaria centroide, brazos alineado/global/
revuelto/placebo/constante, umbral numérico 50 %.
Sin tocar la cadena ni la ronda en curso.

Diagnóstico: el ajuste cerrado generaliza mal con 48 escenas
maestro; la correspondencia foto->dibujo es no lineal y el
ridge necesita más parches pareados. Un solo cambio: maestro
de 48 a 384 escenas pareadas. Todo lo demás idéntico a la
corrección 1; lambda solo en dev; sellado intacto.

# Correccion wspx-anime: encoder residual (2026-12-31)

Principal NEGATIVO honesto: reduccion sellada 3,28 % frente a
puerta 50 %; controles global/placebo/constante peores, centroide
1,88 px. Diagnostico en dev: la activacion cae de RMS 0,26 en la
capa 1 a 0,014 en la 6; sin residuales la senal se apaga, al
contrario que los bloques residuales de Wan citados en la fuente.

Retorno y correccion: volver al ultimo positivo metodologico
(fuentes verificadas, controles de igual norma) y cambiar una
sola cosa: conexiones residuales en las capas 2-6 del encoder
miniatura. Todo lo demas igual: seis tensores, solo rebanada
actual, ajuste cerrado secuencial, decodificador intacto.
Fuera de la cadena, ronda 187 intacta, sin push, nada encolado.
Licencia y procedencia igual que PLAN.md; MCP validate_plan
antes de medir; checkpoint results.json; presupuesto de bytes
<= 4096; riesgos y parada igual que PLAN.md. Semillas nuevas
(train/dev/sellado) para no ajustar sobre el sellado principal.
Control revuelto y constante, sellado ood, metrica secundaria
bytes que viajan, umbral numerico sin mover.

## Puerta correccion (declarada antes, identica)

POSITIVO si: reduccion sellada >= 50 %; supera global, placebo
de misma norma y constante en >= 20 puntos; centroide <= 1,0 px
y no peor que base en mas de 0,25 px; solo seis tensores y solo
rebanada actual; decodificador byte-identico; bytes <= 4096.
PARCIAL si reduccion >= 50 % sin alguna clausula. NEGATIVO si
reduccion < 50 %. Veredicto honesto, puerta principal intacta.

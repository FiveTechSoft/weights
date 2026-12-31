# Correccion 2 wspx-anime: editar conv2 residual (2026-12-31)

Principal NEGATIVO (3,28 %) y correccion 1 NEGATIVA (1,44 %):
en ambas el tensor editado era el camino principal y el objetivo
de preactivacion apenas era alcanzable (train 13 % maximo).
La fuente dice otra cosa: cinco tensores estan al final de
bloques residuales, donde el bloque suma una correccion a los
rasgos que recibe, y ahi se resuelve la correccion que cierra
parte de la brecha.

Retorno y correccion: cambiar una sola cosa de diseno, el sitio
de edicion. Encoder miniatura = tallo fijo + seis bloques
residuales; en cada bloque se edita solo la segunda convolucion
temporal (rebanada actual), cuya salida se suma al atajo. Ajuste
secuencial cerrado ridge hacia el peso base, sin gradiente,
decodificador intacto. Semillas nuevas train/dev/sellado.
Fuera de la cadena, ronda 187 intacta, sin push, nada encolado.
Licencia y procedencia igual que PLAN.md; MCP validate_plan
antes de medir; checkpoint results.json; presupuesto de bytes
<= 4096; riesgos y parada igual que PLAN.md. Control revuelto
y constante, sellado ood, metrica secundaria bytes que viajan,
umbral numerico sin mover.

## Puerta correccion 2 (declarada antes, identica)

POSITIVO si: reduccion sellada >= 50 %; supera global, placebo
de misma norma y constante en >= 20 puntos; centroide <= 1,0 px
y no peor que base en mas de 0,25 px; solo seis tensores y solo
rebanada actual; decodificador byte-identico; bytes <= 4096.
PARCIAL si reduccion >= 50 % sin alguna clausula. NEGATIVO si
reduccion < 50 %. Veredicto honesto, puertas anteriores intactas.

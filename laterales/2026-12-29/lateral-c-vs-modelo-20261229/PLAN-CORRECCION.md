# Correccion C vs nuestro modelo (2026-12-29)

Retorno al ultimo positivo y correccion de una sola cosa.
Principal PARCIAL honesto: clausulas 1-4 cruzadas (receta
C-mini retenido_ood 99.67%, control_revuelto 27.58%, tabla
0.17%, constante 25.17%, I=2252.8), clausula 5 no: 1 solape
entre programas vividos de la tabla y sellados de prediccion
(la tabla acerto 1 de 300 por coincidencia de parametros).
Causa: los vividos se generaron en el mismo espacio de
parametros que los sellados. Correccion de una cosa: los
vividos de la tabla se generan con init en 100..119, fuera
del rango sellado init 0..19, disjuntos por construccion;
todo lo demas identico, misma puerta declarada en PLAN.md
sin moverla: POSITIVO si receta retenido_ood >= 90% (juicio
y prediccion >= 85%), control_revuelto/tabla/constante
<= 65%, recuento de nuestro modelo identico, tabla
comparativa en escala comun I y alcance/byte con
metrica_secundaria de sistema completo (umbral de metrica
secundaria declarado: reportada para ambos, bytes > 0, sin
umbral de cruce), solape 0. Umbral_numerico en cada
clausula. Brazos, bytes, riesgos, parada y veredicto
honesto como en PLAN.md: fuera de la cadena,
sin_tocar_cadena, ronda 187 intacta, sin_push, sin commit,
nada_encolado: nada encolado a la cadena; la cadena elige.
Presupuesto de bytes a igual coste: receta y revuelto los
mismos 32 bytes. Repo intacto, checkpoint results.json, MCP
validate_plan kind='lateral' antes de re-medir.

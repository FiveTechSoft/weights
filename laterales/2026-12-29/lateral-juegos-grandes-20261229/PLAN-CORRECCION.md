# Correccion juegos grandes (2026-12-29)

Principal honesto: Go 100/ko 100/territorio 100 y
ajedrez legal 99,84/captura 99,26/jaque 95,55/mate
90,48/especiales 99,30 cruzan, pero la clausula 4 no:
la tabla de ajedrez viaja con solo 46x los bytes del
artefacto porque contamos 2092 contextos de patron
(incluidos ilegales y destino vacio/enemigo duplicados)
= 3663 bytes. Retorno al ultimo positivo y una sola
cosa: comprimir la representacion del patron —guardar
solo desplazamientos legales, compartir destino
vacio/enemigo salvo contradiccion vivida (el peon, como
la correccion positiva del ajedrez de hoy), bloqueado
implicado por ausencia— sin cambiar predicciones.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real con
validate_plan kind='lateral' antes de medir: mcp.
Checkpoint: results.json. Presupuesto CPU segundos: 10
semillas. Parada declarada: mismas semillas y sellado,
puerta de PLAN.md sin mover; veredicto honesto.
brazos: aprendiz, control_revuelto mismos bytes,
constante, tabla que memoriza. bytes que viajan a 14
bits por patron guardado mas 1 byte de especiales.
retenido_ood balanceado por clase. metrica_secundaria:
I y alcance/byte. Umbral_numerico: la puerta original
completa, incluida tabla >= 100x bytes y <= 70%.
Riesgos: los mismos de PLAN.md; si la compresion cambia
alguna prediccion, se declara y el veredicto es el que
salga.
Presupuesto de bytes a igual coste entre brazos; nada
encolado a la cadena, la cadena elige; umbral de
metrica secundaria declarado: I y alcance se reportan
con valores > 0.

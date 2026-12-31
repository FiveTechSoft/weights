# Correccion 1 (retorno y correccion, 2026-12-31)

Principal: episodios 900 jugadas, 0 ilegales, pesos cambian
(distancia 0,309), pero el episodio 3 de aprendizaje capturo
357 piedras de golpe (un grupo enorme murio) y quedo en 543
piedras finales, bajo la clausula 2 de la puerta (>=700).
La puerta no se mueve.

Una sola cosa cambia: la regularizacion ridge del aprendiz
sube de lambda=8 a lambda=120, para que los pesos se
reescriban mas despacio y no arreen a las piedras a morir en
masa. Todo lo demas igual: mismas semillas, misma puerta,
mismos controles. Si tampoco cruza, veredicto honesto.

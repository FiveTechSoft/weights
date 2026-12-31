# Correccion 2 (retorno y correccion, 2026-12-31)

Correccion 1 (lambda=120): episodio 3 aun capturo 301 y
quedo en 599 piedras, bajo la clausula 2 (>=700). Con pesos
cero la misma semilla da 900 piedras y 0 capturas: el sesgo
aprendido, aun pequeno, arrea el juego a contacto denso y un
grupo enorme muere de golpe. La puerta no se mueve.

Una sola cosa cambia sobre la correccion 1: el ruido de
exploracion declarado sube de 0,35 a 1,0, para que el sesgo
de los pesos guie sin arrear. Mismas semillas, misma puerta,
mismos controles. Si tampoco cruza, veredicto honesto.

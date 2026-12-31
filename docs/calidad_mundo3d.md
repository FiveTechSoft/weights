# Escalera de calidad de un mundo 3D que aprende

Ejemplo dinamico: `docs/libro/calidad-mundo3d.html`.
Codigo: `examples/calidad_mundo3d.py` (`--quick`).

Cuatro peldanos de calidad visual medible (rejilla, alturas,
materiales, pasos de luz/sombra, props y agentes dinamicos)
y un agente que vive episodios en la ciudad del peldano
mayor reescribiendo sus 10 pesos tras cada episodio con
ridge en formula cerrada, sin gradientes ni maestro.

Indice de detalle (proxy de riqueza de escena, no
fotorrealismo): peldano 0 = 300, peldano 3 = 21632
(72,1x), monotono creciente. Sellado nunca vivido
(80 episodios): aprendiz 100%, pesos cero 0%, revueltos
1,25%, a mano 100%; pasos medios 29,5; 0 ilegales;
20 bytes que viajan, I=4937,5.

Limite honesto: ciudad de juguete, rasgos dados con valores
descubiertos, voraz a 1 paso. Escalar el proxy visual no
demuestra calidad artistica de gran produccion; demuestra
que la riqueza de escena y el comportamiento aprendido
pueden crecer juntos y medirse sin trampas.

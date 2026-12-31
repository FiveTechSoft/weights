# Geometria viva: la figura que se organiza aprendiendo

Una mancha sin forma se convierte, experiencia a experiencia,
en una estructura geometrica organizada y compleja. No porque
alguien la dibuje mejor, sino porque sus pesos aprenden la ley.

## La ley oculta

La figura verdadera es una curva armonica con armonicos
h en {1, 5, 9} y amplitudes 1, 0.45 y 0.18. Como todo h es
1 mod 4, la figura tiene simetria rotacional exacta de orden 4.
Sobre ella viven 24 nodos, cuerdas estrella de paso 5 y dos
anillos escalados 1/sqrt(2) y 1/2.

## El aprendiz

24 rasgos armonicos dados (cos/sin hasta 12t) y 48 pesos,
inicialmente cero: un punto. Vive experiencias (angulo, punto
con ruido) y tras cada lote reescribe sus pesos con ridge en
formula cerrada, sin gradientes ni maestro.

## Organizacion medida, no decoracion

- Deduccion sellada: acierta el 100% de 200 puntos nunca
  vividos tras 160 experiencias (0% al empezar).
- Simetria de orden 4: 0 -> 0.993.
- Relaciones: las longitudes de cuerda se repiten con periodo
  6 nodos, como manda la simetria: 0 -> 1.
- Indice de organizacion (producto de las tres): 0 -> 0.993.
- Complejidad: de 12 armonicos ruidosos a exactamente los 3
  de la ley. Aprender apaga pesos: la inteligencia es
  organizacion, no cantidad.

Controles: pesos revueltos (mismos 96 bytes) deducen 0%;
pesos cero, 0%. I = 10.4 en 96 bytes.

## Probarlo

- Online: pagina dinamica `libro/geometria-viva.html`
  (nivel D, corre en el navegador; clic para dar experiencias).
- Local: `python3 examples/geometria_viva.py --quick`

Limite honesto: los rasgos estan dados; el modelo descubre los
valores, no la familia armonica. Es una miniatura con ley
construida: refleja el mecanismo (organizacion emergente
medida sellada), no inteligencia general.

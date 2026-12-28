# ¿Cuánta «inteligencia» hay en el dibujo de la lápida? — PARCIAL (2026-12-28)

Lateral fuera de cadena, sin tocar la ronda en curso ni la cadena,
nada encolado, sin commit ni push. Puerta en PLAN.md validada con MCP
`validate_plan` kind=lateral (ok tras añadir la cláusula de cadena);
`round_status` consistente (spec §9.151, ronda 187). Base: informes
gráfico/libro 2026-12-28; medido sobre la reconstrucción del libro
(p. 67), no sobre la piedra. Analogía declarada: compresión con
deducción no es inteligencia general.

## Medido
- **Descripción de la forma**: ~8 parámetros (losa 750, radios 240/205,
  paso 5, cuadrado 230, r=50, 3 letras + sur vacío) ≈ **16 B** con
  decodificador geométrico compartido; el programa Python que la genera,
  con comentarios, **611 B** (~100 palabras).
- **Lo deducible sin ver**: 120 puntos especiales exactos (24 vértices +
  96 intersecciones de cuerdas en 8 radios exactos), 4 radios ÷√2
  predichos con error ≤0,96 mm frente a los rotulados, orientación
  única (4,58 bits: 1 de 24 ordenaciones), y toda la tinta: 19.464 px
  a 1 mm sin contar letras ni círculos de cuadrante (cota inferior).
- **Tabla** (todo punto de tinta guardado, 4 B/punto): 77.856 B;
  bitmap crudo 70.313 B. Compresión forma/tabla: **127×** con el
  programa entero, **~4.900×** con parámetros. Retenido deducido: 100%
  dentro de 1 mm. Esas dos cláusulas de la puerta se cruzan de sobra.
- **Control revuelto, la cláusula que falla**: un dibujo aleatorio con
  los mismos trazos también comprime, porque cualquier segmento se
  describe por sus extremos (~120 B de extremos frente a ~52.000 B de
  su tabla de tinta). Comprimir no es lo especial de la lápida: lo
  especial es que sus parámetros se comparten —un radio genera 12
  vértices, 48 intersecciones y la cadena ÷√2— y por eso viaja en
  16 B frente a ~120 B del azar (7,5× más económica) y deduce radios
  y orientación que el azar no deduce.

## Veredicto según puerta: PARCIAL
Forma que paga en compresión y deducción, pero la cláusula del control
no se cumple tal como se declaró: todo dibujo de líneas comprime. La
«inteligencia» medible aquí es economía de parámetros compartidos,
no compresión a secas ni un mensaje.

## Comparable con qué (medido por nosotros)
- Símbolo elaborado: 113 B que deducen 99,8% OOD; tabla 1.740 B, 7,7%.
  La lápida (16–611 B, deducción geométrica exacta) está en esa liga:
  forma pequeña que implica mucho.
- Artefacto vectores: 4.078 B, 4,1275 bpb en texto retenido. La lápida
  viaja en menos bytes pero solo predice a sí misma; el artefacto
  predice texto no visto. Ahí el artefacto es «más inteligente».
- Libro como tabla: 121.922 B, 1,059 bpb. Doscientas veces el programa
  de la lápida, y aun así solo memoriza fraseología.

## Qué texto tendría cantidad similar
El equivalente honesto es una **receta o fórmula**, no un relato:
«estrella de doce paso cinco, radios 240 y 205, cuadrado 230, Alef al
norte, Mem al oeste, Shin al este, sur vacío» —unas 20 palabras que
implican los 19.464 puntos de tinta—. Como texto sería un proverbio o
una instrucción de taller: poquísimas palabras, deducción exacta, cero
conocimiento del mundo fuera de la figura. Un texto con la misma
economía y además mundo sería lo que buscamos en nanoWSP y aún no
tenemos: el símbolo de 113 B es lo más cerca que hemos estado.

Símil: la lápida es como la tabla de multiplicar escrita como fórmula
—«suma el número consigo mismo n veces»— frente a la tabla entera
memorizada: la inteligencia está en la fórmula, no en la tinta.

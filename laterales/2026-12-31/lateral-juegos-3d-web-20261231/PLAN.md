# Lateral juegos solos en 3D web (2026-12-31)

Antonio el 2026-12-31: «en las paginas web del repo en donde
se ven los juegos jugando solos, usa 3D siempre que puedas,
para que se vean muy vistosos». Pregunta: pueden las paginas
dinamicas de ajedrez, go, rubik, sudoku y mundo verse en 3D
vistoso (canvas con proyeccion isometrica/perspectiva, piezas
con altura, sombras, rotacion arrastrable) sin perder lo que
se mide: juegan solos y sus pesos se reescriben conforme
aprenden, verificado en node con el nucleo identico al de la
pagina.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 600 maximo.
Parada declarada: no se ajustan semillas ni umbrales tras
ver resultados; veredicto honesto.
Retorno y correccion: si una clausula no cruza, volver al
ultimo positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Diseno declarado

Cinco paginas autocontenidas sin red en parche/docs/libro/:
ajedrez-3d.html, go-3d.html, rubik-3d.html, sudoku-3d.html,
mundo3d-vistoso.html. Render comun: canvas 2D con
proyeccion 3D propia (rotacion yaw/pitch arrastrable,
caras con sombreado, sombras, altura por pieza/celda);
sin librerias ni CDN. Cada pagina incrusta su nucleo puro
JS entre marcadores CORE-BEGIN/CORE-END, identico al que
node ejecuta en la verificacion.

- Ajedrez: nucleo real ya verificado (core.js del lateral
  ajedrez-web: legalidad completa sin enroque/al paso,
  aprendiz ridge 8 pesos). Tablero 3D con piezas-torre de
  altura por valor, partida self-play animada, pesos tras
  cada partida.
- Go 7x7: self-play voraz con 6 pesos (captura, libertades,
  influencia, borde, ojo, aleatorio declarado), captura
  real por libertades, reescritura ridge tras cada partida
  desde sus posiciones. Piedras esferas 3D sobre tablero
  con grosor.
- Rubik 2x2: cubo 3D real con caras coloreadas que gira
  (animacion de giro de capa), mezcla y resolucion por
  busqueda bidireccional en el modelo aprendido; pesos de
  heuristica reescritos por lote de giros vividos.
- Sudoku 9x9: rejilla 3D en perspectiva, celdas que se
  elevan al deducir, traza paso a paso con el por que;
  regla de pares 8 bytes, busqueda MRV arnes declarado.
- Mundo: ciudad voxel ya 3D, version vistosa con camara
  orbital, edificios con ventanas, sombras y agente que
  aprende episodio a episodio (nucleo del lateral mundo3d).

Retenido_ood sellado: semillas nuevas por juego nunca
vividas en la pagina. Controles: control_revuelto = pesos
permutados mismos bytes; constante = pesos cero.
Presupuesto de bytes a igual coste declarado por juego.
metrica_secundaria: pasos/tiempo de animacion por jugada;
umbral de metrica secundaria declarado: pagina < 60 KB.
Umbral_numerico en cada clausula.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo:
1. Las 5 paginas existen, sin red (0 http/https/src=),
   cada una con canvas, proyeccion 3D (yaw/pitch) y
   controles reproducir/pausa.
2. Nucleo identico pagina==node (extraccion por
   marcadores, hash igual) y en node cada juego avanza:
   ajedrez partida completa 0 ilegales y pesos cambian;
   go partida completa 0 ilegales y pesos cambian; rubik
   resuelve >= 90% de 20 mezclas selladas de 8 giros;
   sudoku resuelve 20/20 sellados; mundo sellado >= 50%.
3. Pesos cambian conforme aprende en los 5 (distancia
   > 0,01 entre inicio y fin) y se muestran en pagina.
4. Determinismo 2/2 en node (mismas cifras).
5. Cada pagina < 60 KB; regeneracion byte-identica.
6. I y bytes declarados por juego en results.json.
PARCIAL si cruzan 1 y 3 pero no todo 2. NEGATIVO en otro
caso. Veredicto honesto (veredicto). Riesgos: render 3D
propio sin WebGL (canvas), miniaturas ya declaradas en
sus laterales, parche no aplicado hasta cierre 187 (web
publica sigue antigua, vigilancia activa). Siguiente
pieza sin encolar: aplicar al cierre 187 y avisar.

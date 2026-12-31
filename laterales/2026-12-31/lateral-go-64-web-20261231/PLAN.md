# Lateral Go 64x64 web 3D (2026-12-31)

Antonio el 2026-12-31: «el tablero de go, 64 x 64». Pregunta:
puede la pagina dinamica de Go pasar del 7x7 al tablero
64x64 (4096 intersecciones, mucho mas grande que el 19x19
clasico) en 3D vistoso, jugando solo, con captura real por
libertades, ko simple y pesos que se reescriben conforme
aprende, verificado en node con el nucleo identico al de la
pagina, sin que el navegador se atasque.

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

Pagina autocontenida sin red en parche/docs/libro/go-64-3d.html.
Canvas 2D con proyeccion 3D propia (yaw/pitch arrastrable,
tablero con grosor, piedras esfericas con sombreado y sombra,
ultima jugada resaltada); sin librerias ni CDN. Nucleo puro
JS entre marcadores CORE-BEGIN/CORE-END, identico al que node
ejecuta en la verificacion.

- Tablero GN=64, 4096 intersecciones. Captura real por
  libertades (flood con parada temprana), suicidio prohibido,
  ko simple por hash del tablero anterior solo si hay captura.
- Jugador voraz con 6 pesos (captura, libertades propias,
  contacto rival, contacto propio, centro, no-borde),
  6 pesos = 24 bytes float32 a igual coste en todos los brazos.
- Arnes declarado (honesto): en 64x64 evaluar las 4096
  casillas por jugada es inviable en vivo; los candidatos son
  las casillas vacias a distancia <=2 de alguna piedra mas
  una muestra determinista de casillas vacias (semilla), y la
  apertura siembra cerca del centro. La ley de captura y la
  legalidad son exactas; el arnes solo limita donde mira.
- Episodio: 900 jugadas maximas (un 64x64 completo serian
  ~3000; se declara episodio, no partida completa clasica).
  Tras cada episodio, reescritura ridge de los 6 pesos desde
  los rasgos elegidos por el ganador/perdedor.
- Brazos: aprendiz (pesos reescritos), constante = pesos
  cero, control_revuelto = pesos permutados mismos bytes.
  Controles a igual coste de bytes.
- Retenido_ood sellado: semillas nuevas nunca vividas en la
  pagina para medir episodios sellados tras aprender.
  metrica_secundaria: tiempo node por episodio y tamano de
  pagina; umbral de metrica secundaria declarado: pagina
  < 60 KB y episodio node < 5 s.
- Vista previa privada actualizada: la tarjeta Go de
  web-nueva-wsplang-preview.html pasa a Go 64x64 con la
  pagina nueva embebida; sin aplicar al repo (web publica
  sigue antigua hasta cierre 187).

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, con umbral_numerico en cada clausula:
1. La pagina existe, sin red (0 http/https/src=), canvas,
   proyeccion 3D (yaw/pitch), controles reproducir/pausa,
   GN=64 y 4096 intersecciones declaradas en pagina.
2. Nucleo identico pagina==node (extraccion por marcadores,
   hash igual) y en node: 3 episodios de aprendizaje de
   900 jugadas completos, 0 ilegales, capturas > 0 en total,
   piedras finales >= 700 por episodio.
3. Pesos cambian conforme aprende: distancia > 0,01 entre
   inicio y fin, y se muestran en pagina.
4. Sellado retenido_ood: 4 episodios con semillas nuevas,
   0 ilegales, completos; cifras de aprendiz, constante y
   control_revuelto declaradas (sin exigir victoria: en
   64x64 voraz el margen es ruidoso y se dice).
5. Determinismo 2/2 en node (mismas cifras).
6. Pagina < 60 KB; regeneracion byte-identica; episodio
   node < 5 s; bytes e I declarados en results.json.
PARCIAL si cruzan 1 y 3 pero no todo 2. NEGATIVO en otro
caso. Veredicto honesto (veredicto). Riesgos: 64x64 no es
el Go clasico 19x19 (es lo pedido por Antonio, se declara),
arnes de candidatos declarado, episodio de 900 jugadas no
es partida completa, render 3D propio sin WebGL, parche no
aplicado hasta cierre 187. Siguiente pieza sin encolar:
aplicar al cierre 187 y avisar.

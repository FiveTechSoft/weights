# Ajedrez figuras realistas web — POSITIVO (2026-12-31)

Antonio: «las figuras del ajedrez han de ser realistas». Todo
con MCP: validate_plan 17/17 antes de construir. Ronda 187
intacta, nada encolado, sin push.

## Que cambio

- Piezas Staunton reconocibles torneadas por perfil de
  revolucion (28 segmentos): peon con bola, torre almenada,
  alfil con mitra y corte diagonal, dama con corona de 8
  puntas con bolas, rey con cruz. Caballo extruido con hocico,
  crin, orejas y ojo (perfil corregido una vez tras inspeccion
  visual de siluetas, sin mover la puerta).
- Materiales marfil/ebano con luz direccional y borde, sombras
  elipticas, tablero de madera con marco, camara arrastrable.
- Frase de Antonio en la pagina: «Un modelo estatico de IA
  esta muerto. Los modelos de IA nuestros estan vivos.»
  Slogan «Tecnologia para mejorar la vida de todos».
- Nucleo de juego conservado byte a byte: solo cambia el
  dibujo, los pesos se siguen reescribiendo tras cada partida.

## Verificacion (verify.js, results.json)

Nucleo identico al verificado (hash 3bdf9ddc523e), 12 partidas
selladas, 905 jugadas, 0 ilegales, pesos cambian (distancia
1,1625), sellado vs cero 87,5 %. Las 6 piezas con perfil
propio presentes, frase y slogan presentes, sin red, sintaxis
del render valida, pagina 17.532 bytes. Vista previa privada
regenerada byte-identica (194.893 bytes, 10 paginas).
Siluetas inspeccionadas visualmente; sin captura en navegador
real, declarado.

## Limites honestos

Vista previa privada temporal; web publica del repo sigue
antigua y sin aplicar (parche en parche/docs/libro/
ajedrez-realista.html, se aplica al cierre de la 187). Fuerza
de patio, voraz a 1 jugada, sin enroque ni al paso. Enlace
temporal caduca 2027-01-02; cualquiera con el enlace puede
abrirlo, no compartir. Puede descargarse en vez de abrirse:
abrir desde Descargas.

Vista previa: https://muse.ai/files/1206987052509189/2181946132682463/7mcoymzgb8juvf4u5o3pa6r6/web-nueva-wsplang-preview.html

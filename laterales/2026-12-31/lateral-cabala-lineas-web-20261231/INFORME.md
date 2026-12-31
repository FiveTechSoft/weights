# Informe lateral — cábala: líneas y conexiones visibles (2026-12-31)

Antonio: «en la esfera (o circulo) no aparece nada (en el video
si), haz que se vean las lineas y conexiones como en el video».

**Veredicto: POSITIVO, todo con MCP** (`validate_plan` 17/17
antes de construir, más `server_info` y `round_status` de solo
lectura; ronda 187 intacta, nada encolado a la cadena, sin push).

## Diagnóstico

Tenía razón: las 231 cuerdas de la red se pintaban con alfa
0,10, casi invisibles, y las cuerdas de la palabra solo se
dibujaban en un ciclo animado que las borraba. La esfera se
veía vacía.

## Corrección (retorno y corrección, puerta sin mover)

- Red completa siempre visible: las 231 puertas entre las 22
  letras con alfa 0,38 y grosor 1 sobre el disco negro, como la
  telaraña del vídeo, más 22 radios centro→letra alfa 0,30.
- Anillos concéntricos encima de la red con anillo rojo grueso
  (grosor 8, alfa 0,95) y borde de la esfera visible.
- Cuerdas de la palabra persistentes: polilínea completa en
  blanco grosor 3,5 con halo rojo grosor 8 en todos los frames;
  la animación solo mueve el punto de luz encima, nunca borra.
  Nodos numerados más grandes y letras de la palabra en círculo
  negro con borde rojo, como en el vídeo.
- Dibujo inmediato al abrir (primer frame sin esperar a
  `requestAnimationFrame`), bucle único rAF y redibujo de
  respaldo por intervalo: la esfera nunca aparece vacía.
- Núcleo, idiomas ES/EN, diccionario y guematría intactos.

## Verificación (node, stub que graba trazos)

Puerta **42/42**:

- 181 frames grabados; en todos: red+radios = 253 líneas con
  alfa ≥ 0,30 (mínimo medido 253), cuerdas blancas completas de
  la palabra presentes, halo rojo presente, letras y nodos
  presentes.
- Anillos en el frame: 17 trazos de arco grosor ≥ 1,6, con 3 de
  anillo rojo grueso.
- חמה por defecto, guematría 53, 22 letras, 231 puertas,
  clases 3/7/12, diccionario ES 81 / EN 82, 12 casos fijos
  exactos, página sin red, un h1, 180 frames sin errores.
- Sellado de no-regresión idéntico: aprendiz 107/211 = 50,7 %
  frente a revuelto 106/211 = 50,2 %, bajo la puerta de
  aprendizaje como antes; no se reclama.

## Entrega

- Vista previa privada actualizada solo en cabala-tora (14
  páginas, demás hash intacto, 546.114 B).
- Enlace entregado SOLO de la página cábala (33.099 B), como
  pidió Antonio: no la web de weights. Caduca el 2027-01-02;
  cualquiera con el enlace puede abrirlo, no compartir; puede
  descargarse en vez de abrirse: abrirlo desde Descargas.

## Límites honestos

Sin captura en navegador real en esta VM: la verificación graba
los trazos, alfa y grosores pedidos al canvas; el contraste
final lo juzga Antonio en su pantalla. Parche sin aplicar a la
web pública. Reproducción de lo visible en el vídeo/capturas,
sin inventar funciones; ninguna afirmación cabalística.

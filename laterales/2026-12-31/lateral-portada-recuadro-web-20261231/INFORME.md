# Recuadro portada movilidad mayor, animación visible — POSITIVO (2026-12-31)

Antonio, con captura del recuadro «Movilidad viva, aprendiendo
ahora» (iframe 420px con scroll dentro): «aumenta el tamaño de
este recuadro y que por defecto ya se vea la animacion». Todo
con MCP: `validate_plan` kind='lateral' 17/17 antes de
construir, más `server_info` y `round_status` de solo lectura
(ronda 187 última, siguiente 188, consistente). Ronda 187
intacta, nada encolado, sin push, repo sin tocar en este
lateral.

## Qué cambió

- Hero a una columna: el recuadro pasa de media columna a todo
  el ancho del contenedor. Iframe con aspect-ratio 16/8.6, el
  mismo de la escena, min-height 340px y sin scroll: en
  escritorio ~1150x618px frente a ~570x420px, y en cualquier
  ancho la animación lo llena exacto sin deformarse.
- Animación visible por defecto: al rellenar el iframe se
  inyecta el estilo `hero-solo-animacion` en el srcdoc, que
  oculta nav, cabecera, paneles y pie de la página embebida y
  deja solo la escena 3D en marcha, sin tener que bajar dentro
  del recuadro. La página piloto-movilidad embebida (PAGES) no
  se tocó: 61.560 B, sha256 3e0f2f98…, idéntica por relectura;
  núcleo y cifras selladas intactos (R² 0,986 · 14 bytes).
- Botón «Abrir a pantalla completa» sigue llevando a la página
  completa con controles; frase, slogan, WSPLang sin guion,
  KPIs y 11 tarjetas intactos.
- Parche para el repo en `parche/docs/index.html` (hero 1
  columna + iframe a `libro/piloto-movilidad-3d.html` con la
  misma inyección de estilo same-origin al cargar), generado
  por `build_page.py`; `update_preview.py` aplica lo mismo a
  la vista previa releyéndola antes de escribir.

## Puerta (declarada en PLAN.md antes de medir)

1. Recuadro mayor, hero 1 columna + aspect-ratio, sin 420px: SÍ.
2. Solo animación al abrir, sin scroll, srcdoc sin clic: SÍ.
3. Movilidad embebida idéntica (61.560 B, sha 3e0f2f98…),
   ángulo aéreo diagonal; métrica en el bloque: SÍ.
4. Frase, slogan, WSPLang, openPage y 11 tarjetas: SÍ.
5. Sin http en el hero (896 B), regeneración byte-idéntica
   (sha b38ffdff…), parche repo con inyección: SÍ.
6. Runtime en node: srcdoc = página exacta + estilo inyectado,
   canvas y «Demo en marcha» presentes (61.941 B): SÍ.
7. Vista previa actualizada y verificada por relectura: SÍ.

Veredicto: POSITIVO (puerta completa en verify.js).

Vista previa privada (caduca 2027-01-02; cualquiera con el
enlace puede abrirlo, no compartir; puede descargarse en vez
de abrirse: abrir desde Descargas):
https://muse.ai/files/1206987052509189/33767277066240821/cxjzygrzuhf8se2m27gqzvi4/web-nueva-wsplang-preview.html

## Límites honestos

Datos simulados declarados en la propia demo; WebGL propio
sin texturas fotográficas; verificado por relectura y runtime
simulado en node, sin captura en navegador real en esta VM.
Parche sin aplicar en este lateral (sin push): la web pública
sigue con el recuadro anterior hasta que el agente principal
aplique el bloque a docs/index.html. Siguiente pieza sin
encolar: aplicar al repo y avisar.

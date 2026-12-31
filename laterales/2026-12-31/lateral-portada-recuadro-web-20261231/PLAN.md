# Plan lateral — recuadro portada movilidad mayor, animación visible (2026-12-31)

Antonio, con captura del recuadro «Movilidad viva, aprendiendo
ahora» (iframe 420px, con barra de scroll dentro): «aumenta el
tamaño de este recuadro y que por defecto ya se vea la
animacion».

## Objetivo

Recuadro de movilidad de la portada mucho mayor y con la
animación visible por defecto al abrir, sin scroll dentro del
iframe ni clic:

- Hero a una columna: texto arriba y recuadro a todo el ancho
  del contenedor (antes media columna, 420px de alto).
- Iframe con aspect-ratio 16/8.6, el mismo de la escena, para
  que la animación lo llene exacto en cualquier ancho sin
  deformarse: en escritorio ~1150x618px frente a ~570x420px.
- Dentro del iframe, solo la animación: al rellenar el srcdoc
  se inyecta un estilo «hero-solo-animacion» que oculta nav,
  cabecera, paneles y pie de la página embebida y deja la
  escena a pantalla completa del recuadro, sin scroll. La
  página piloto-movilidad embebida (PAGES) no se toca: mismo
  hash, núcleo y cifras selladas intactos (R² 0,986, 14 bytes).
- Botón «Abrir a pantalla completa» sigue llevando a la página
  completa con sus controles. Frase, slogan WSPLang, KPIs y
  tarjetas intactos.

## Método

- Todo con MCP: validate_plan kind='lateral' sobre este plan
  antes de construir, más server_info y round_status de solo
  lectura. Mejora MCP propuesta si el uso revela fricción.
- Lateral fuera de la cadena: ronda 187 intacta, nada
  encolado, sin push, repo sin tocar. Parche en
  parche/docs/index.html generado por build_page.py (bloque
  hero para el repo, iframe a libro/piloto-movilidad-3d.html
  con inyección de estilo same-origin al cargar);
  update_preview.py aplica lo mismo a la vista previa
  releyéndola justo antes de escribir (otros laterales la
  actualizan en paralelo) y tocando solo hero, su CSS y su
  script de arranque.
- Retorno y corrección si la puerta falla: un cambio cada
  vez, puerta sin mover, veredicto honesto.

## Puerta (declarada antes de medir)

1. Recuadro mayor: hero a una columna (grid-template-columns:1fr
   en la regla principal del hero) e iframe aspect-ratio 16/8.6
   con min-height >= 320px; ya no height:420px fijo.
2. Animación visible por defecto: script de arranque inyecta
   estilo hero-solo-animacion (oculta nav/.hero/.grid/footer de
   la embebida, overflow hidden, escena sin margen) y rellena
   el iframe al cargar, sin clic.
3. Página piloto-movilidad embebida idéntica por hash a la
   anterior y con ángulo aéreo diagonal y demo en marcha;
   métrica R² sellado 0,986 · 14 bytes en el bloque.
4. Resto de portada intacto: frase modelo estático/vivo,
   slogan, WSPLang sin guion, openPage y tarjetas presentes.
5. Sin red externa nueva en el bloque hero; regeneración del
   parche byte-idéntica; parche repo con iframe a libro/ y la
   misma inyección de estilo.
6. Runtime simulado en node: el script extraído rellena el
   iframe con la página exacta más el estilo inyectado, con
   canvas y «Demo en marcha» presentes.
7. Vista previa privada actualizada y verificada por relectura.

## Límites honestos previstos

Datos simulados declarados en la propia demo; WebGL propio sin
texturas fotográficas; verificado por relectura y runtime
simulado en node, sin captura en navegador real en esta VM;
parche sin aplicar (sin push), la web pública sigue con el
recuadro anterior hasta que el agente principal lo aplique.

## Declaraciones MCP

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json, reanudacion desde results.json y la pagina
generada. Presupuesto CPU segundos: 600 maximo.
Parada declarada: no se ajustan semillas ni umbrales tras
ver resultados; si no cruza, parada y veredicto honesto.
Riesgos declarados antes de medir: el estilo inyectado puede
no ocultar todo si la embebida cambia de clases; el hero a una
columna alarga la portada; la vista previa puede cambiar por
laterales en paralelo.
Metrica secundaria: ancho del recuadro = 100% del contenedor y
bytes anadidos a la portada <= 3000, umbral declarado.
Brazos de comparacion declarados a igual coste: aprendiz
vivo de movilidad, control_revuelto (pesos permutados),
constante (pesos cero) y base (media estatica), ya medidos
en el piloto y citados sin cambiar.
Presupuesto de bytes a igual coste: 14 B en todos los brazos,
bytes contados.
Controles declarados: revuelta, apagada (constante cero) y
sin memoria (base estatica). Medida en retenido_ood sellado:
120 episodios nunca vividos, fuera de distribucion de la
vida del aprendiz. Veredicto POSITIVO solo si cruza toda la
puerta; si no, PARCIAL o NEGATIVO honesto.

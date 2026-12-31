# Plan lateral — quitar títulos duplicados en Gaming, ajedrez realista y Sudoku 3D (2026-12-31)

Antonio: «elimina "Piloto Gaming 3D — el NPC que se adapta
al jugador", suficiente el titulo arriba»; después:
«idem ajedrez realista» e «idem Sudoku 3D».

## Objetivo

En las tres demos embebidas de la vista previa quitar solo
el título visible duplicado dentro de la demo: el h1
«Piloto Gaming 3D — el NPC que se adapta al jugador» en
Gaming, el h1 «Ajedrez realista jugando consigo mismo» en
ajedrez realista y el h1 «Sudoku 3D paso a paso» en Sudoku
3D. Queda el título superior del recuadro/carrusel y justo
debajo la animación/demo en marcha. Se conserva el
<title> del documento de cada página para pestaña y
accesibilidad, porque no es el título visible duplicado.
No se toca la portada, el carrusel, las tarjetas, ningún
canvas, control, panel, script/núcleo ni cifra sellada.

## Método

- Todo con MCP: validate_plan kind='lateral' sobre este
  plan antes de construir, más server_info y round_status
  de solo lectura. Mejora MCP propuesta si el uso revela
  fricción.
- Lateral fuera de la cadena: ronda 187 intacta, nada
  encolado, sin push, repo sin tocar. Parche en
  parche/docs/libro/piloto-gaming-3d.html,
  parche/docs/libro/ajedrez-realista.html y
  parche/docs/libro/sudoku-dinamico.html con las tres
  páginas ya sin h1 duplicado para aplicar sobre el main
  vigente; vista previa privada actualizada releyendo la
  vigente justo antes de escribir (otros laterales la
  actualizan en paralelo) y tocando solo esas tres páginas
  embebidas.
- Transformación exacta e idempotente: eliminar una sola
  vez cada h1 exacto declarado; el resto de cada página,
  incluido su script/núcleo, queda byte a byte igual. Las
  demás páginas embebidas y la portada fuera de PAGES
  quedan byte-idénticas.
- Retorno y corrección si la puerta falla: un cambio cada
  vez, puerta sin mover, veredicto honesto.

## Puerta (declarada antes de medir)

1. Títulos duplicados fuera: Gaming, ajedrez y Sudoku
   tienen 0 h1 y 0 veces su h1 exacto; conservan su
   <title> documental y su canvas/demo (umbral numérico:
   h1 eliminados = 3 y restos visibles duplicados = 0).
2. Demo intacta: script/núcleo byte-idéntico en las tres
   páginas, mismo número de canvas y controles/paneles
   presentes; cifras selladas citadas sin cambiar.
3. Resto intacto: portada fuera de PAGES byte-idéntica y
   todas las demás páginas embebidas byte-idénticas.
4. Parche regenerable byte-idéntico con las tres páginas
   y sin red externa nueva.
5. Vista previa privada actualizada y verificada por
   relectura; enlace nuevo entregado.

## Límites honestos previstos

La web pública sigue con los h1 duplicados hasta que el
agente principal aplique el parche sobre el main vigente
y empuje. Verificado por relectura y conteo exacto, sin
captura en navegador real en esta VM. Si otro lateral
actualiza la vista previa en paralelo, se relee justo
antes de escribir y se reaplica solo esta eliminación
sobre esa versión, sin pisar su cambio.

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
Riesgos declarados antes de medir: la vista previa puede
cambiar por laterales en paralelo; el h1 puede venir con
clases o entidades distintas y no casar exacto.
Metrica secundaria: h1 duplicados restantes en las tres
demos = 0 y titulos superiores conservados = 3, umbral
declarado.
Brazos de comparacion declarados a igual coste: aprendiz
vivo de cada demo, control_revuelto (pesos permutados),
constante (pesos cero) y base (media estatica), ya medidos
en cada piloto y citados sin cambiar.
Presupuesto de bytes a igual coste: 14 B en los pilotos,
bytes contados.
Controles declarados: revuelta, apagada (constante cero) y
sin memoria (base estatica). Medida en retenido_ood sellado:
120 episodios nunca vividos en los pilotos, fuera de
distribucion de la vida del aprendiz. Veredicto POSITIVO
solo si cruza toda la puerta; si no, PARCIAL o NEGATIVO
honesto.

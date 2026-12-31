# Plan lateral — quitar título duplicado en Logística 3D (2026-12-31)

Antonio: «elimina "Piloto Logística 3D — el puerto que anticipa" duplicado».

## Objetivo

En la demo embebida de Logística de la vista previa quitar solo
el título visible duplicado dentro de la demo: el h1
«Piloto Logística 3D — el puerto que anticipa». Queda el título
superior del recuadro/carrusel («Logística viva: el puerto que
anticipa») y justo debajo la animación/demo en marcha. Se
conserva el <title> del documento de la página para pestaña y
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
  parche/docs/libro/piloto-logistica-3d.html con la página
  ya sin h1 duplicado para aplicar sobre el main vigente;
  vista previa privada actualizada releyendo la vigente
  justo antes de escribir (otros laterales la actualizan
  en paralelo) y tocando solo esa página embebida.
- Transformación exacta e idempotente: eliminar una sola
  vez el h1 exacto declarado; el resto de la página,
  incluido su script/núcleo, queda byte a byte igual. Las
  demás páginas embebidas y la portada fuera de PAGES
  quedan byte-idénticas.
- Retorno y corrección si la puerta falla: un cambio cada
  vez, puerta sin mover, veredicto honesto.

## Puerta (declarada antes de medir)

1. Título duplicado fuera: Logística tiene 0 h1 y 0 veces
   su h1 exacto; conserva su <title> documental y su
   canvas/demo (umbral numérico: h1 eliminados = 1 y
   restos visibles duplicados = 0).
2. Demo intacta: script/núcleo byte-idéntico en la página,
   mismo número de canvas y controles/paneles presentes;
   cifras selladas citadas sin cambiar.
3. Resto intacto: portada fuera de PAGES byte-idéntica y
   todas las demás páginas embebidas byte-idénticas.
4. Parche regenerable byte-idéntico con la página y sin
   red externa nueva.
5. Vista previa privada actualizada y verificada por
   relectura; enlace nuevo entregado.

## Límites honestos previstos

La web pública sigue con el h1 duplicado hasta que el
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
Metrica secundaria: h1 duplicados restantes en la demo = 0
y titulos superiores conservados = 1, umbral declarado.
Brazos de comparacion declarados a igual coste: aprendiz
vivo de la demo, control_revuelto (pesos permutados),
constante (pesos cero) y base (media estatica), ya medidos
en el piloto y citados sin cambiar.
Presupuesto de bytes a igual coste: 14 B en el piloto,
bytes contados.
Controles declarados: revuelta, apagada (constante cero) y
sin memoria (base estatica). Medida en retenido_ood sellado:
120 episodios nunca vividos en el piloto, fuera de
distribucion de la vida del aprendiz. Veredicto POSITIVO
solo si cruza toda la puerta; si no, PARCIAL o NEGATIVO
honesto.

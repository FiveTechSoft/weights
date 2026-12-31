# Plan lateral — demos solo con título (2026-12-31)

Antonio: en la demo de gaming sobra todo el bloque
«GitHub / Libro · Ejemplos en vivo · Pilotos / Piloto
Gaming 3D — el NPC que se adapta al jugador / Un modelo
estático de IA está muerto. Los modelos de IA nuestros
están vivos. / Tecnología para mejorar la vida de todos ·
Arrastra para girar la cámara… WebGL real: luz por píxel,
castillo, héroe, esbirros y magia…»; «con el titulo
superior es suficiente». Y después: «idem ajedrez».

## Objetivo

En las 12 demos embebidas de la vista previa (movilidad,
logística, agro/invernadero, gaming, ajedrez, Go, Rubik,
Sudoku, mundo 3D, paridad, foto animada y forma
geométrica) quitar la cabecera que sobra: navegación
(GitHub / Libro · Ejemplos en vivo…), kicker/eyebrow,
frase «está muerto / están vivos», slogan «Tecnología
para mejorar la vida de todos» de cabecera y párrafo
descriptivo inicial (lead/sub). Queda solo el título
superior (h1) y justo debajo la demo en marcha, con sus
controles, paneles, pesos y evidencia intactos. En
ajedrez, idem: fuera frase y descripción, queda
«Ajedrez realista jugando consigo mismo» y el tablero.

No se toca la portada (titular «Mejoran cuanto más se
usan», flechas fuera del recuadro, párrafo al ancho del
encabezado) ni ningún núcleo, cifra sellada, control o
panel de evidencia de las demos. Los textos honestos de
límites dentro de paneles se quedan: solo sobra la
cabecera.

## Método

- Todo con MCP: validate_plan kind='lateral' sobre este
  plan antes de construir, más server_info y round_status
  de solo lectura. Mejora MCP propuesta si el uso revela
  fricción.
- Lateral fuera de la cadena: ronda 187 intacta, nada
  encolado, sin push, repo sin tocar. Parche en
  parche/docs/libro/*.html con las 12 páginas ya limpias
  para aplicar sobre el main vigente; vista previa privada
  actualizada releyendo la vigente justo antes de escribir
  (otros laterales la actualizan en paralelo, p. ej.
  invernadero desde arriba) y tocando solo las cabeceras
  de las páginas embebidas.
- Transformación declarada y reversible por construcción:
  se eliminan solo elementos de cabecera identificados
  (nav, kicker, eyebrow, frase, slogan y lead/sub
  iniciales antes de la demo, badges de la hero y el
  párrafo «big» introductorio de foto animada); el resto
  de cada página, incluido su script/núcleo, queda byte a
  byte igual. Verificado comparando página a página que
  al quitar esos elementos del original se obtiene
  exactamente la página nueva.
- Retorno y corrección si la puerta falla: un cambio cada
  vez, puerta sin mover, veredicto honesto.

## Puerta (declarada antes de medir)

1. Solo título en las 12 demos: cada página embebida
   conserva exactamente 1 h1 con su título; cero nav,
   cero kicker/eyebrow, cero frase «está muerto» en
   cabecera, cero slogan de cabecera y cero párrafo
   lead/sub inicial antes de la demo (umbral numérico:
   cabeceras eliminadas ≥ 12 y restos de cabecera ≤ 0).
   En gaming y ajedrez, cero veces el bloque citado por
   Antonio.
2. Demo intacta: en cada página siguen presentes su
   canvas/escena, controles y paneles (marcas por página);
   el script/núcleo de cada página es byte-idéntico al
   anterior y las cifras selladas citadas no cambian.
3. Portada intacta: fuera de las páginas embebidas, la
   vista previa es byte-idéntica a la anterior (titular
   «Mejoran cuanto más se usan», flechas, openPage).
4. Parche regenerable byte-idéntico con las 12 páginas
   limpias y sin red externa nueva.
5. Vista previa privada actualizada y verificada por
   relectura; enlace nuevo entregado.

## Límites honestos previstos

La web pública sigue con las cabeceras hasta que el
agente principal aplique el parche sobre el main vigente
y empuje. Verificado por relectura y conteo exacto, sin
captura en navegador real en esta VM. Si otro lateral
actualiza la vista previa en paralelo, se relee justo
antes de escribir y se reaplica la limpieza sobre esa
versión, sin pisar su cambio.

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
cambiar por laterales en paralelo; una demo puede usar
clases de cabecera distintas y quedar resto visible.
Metrica secundaria: restos de cabecera en las 12 demos
= 0 y titulos h1 conservados = 12, umbral declarado.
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

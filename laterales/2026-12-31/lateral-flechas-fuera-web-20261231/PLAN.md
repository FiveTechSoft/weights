# Plan lateral — flechas fuera del recuadro de animación (2026-12-31)

Antonio: «la flechas laterales situalas fuera del recuadro
de animacion».

## Objetivo

En la portada, las flechas ‹ › de ejemplos están superpuestas
sobre la animación (`position:absolute;left:14px` /
`right:14px` dentro del contenedor relativo del iframe).
Sacarlas fuera del recuadro de animación: fila flex con la
flecha anterior en un carril lateral izquierdo, el iframe de
la animación en el centro (`flex:1;min-width:0`) y la flecha
siguiente en un carril lateral derecho, todo dentro de la
tarjeta `.stage`. Sin posición absoluta ni solape con la
animación; ids `hero-prev`/`hero-next`, aria-labels, título,
descripción, contador y los 12 ejemplos intactos.

## Método

- Todo con MCP: validate_plan kind='lateral' sobre este plan
  antes de construir, más server_info y round_status de solo
  lectura. Mejora MCP propuesta si el uso revela fricción.
- Lateral fuera de la cadena: ronda 187 intacta, nada
  encolado, sin push, repo sin tocar. Parche en
  parche/docs/index.html con la instrucción exacta para
  aplicar sobre el main vigente; vista previa privada
  actualizada releyendo la vigente justo antes de escribir
  (otros laterales la actualizan en paralelo) y tocando solo
  el bloque del recuadro de portada.
- Las 12 páginas embebidas no se tocan: mismo hash conjunto.
- Retorno y corrección si la puerta falla: un cambio cada
  vez, puerta sin mover, veredicto honesto.

## Puerta (declarada antes de medir)

1. Flechas fuera: exactamente 1 `id="hero-prev"` y 1
   `id="hero-next"`, ninguno con `position:absolute` ni
   `left:14px`/`right:14px`; orden en el DOM prev < iframe
   `hero-ejemplo` < next, con el iframe solo dentro de su
   contenedor central y las flechas como hermanas en la fila
   flex (umbral numérico: solapes = 0 por construcción).
2. Identidad salvo el bloque: deshaciendo el cambio se
   recupera byte a byte la vista previa anterior; titular,
   párrafo `.lead` ancho, título y contador intactos.
3. 12 páginas embebidas con hash conjunto intacto.
4. Parche regenerable byte-idéntico y sin red externa nueva.
5. Vista previa privada actualizada y verificada por
   relectura; enlace nuevo entregado.

## Límites honestos previstos

La web pública sigue con las flechas superpuestas hasta que
el agente principal aplique el parche sobre el main vigente
y empuje. Verificado por relectura y geometría DOM/CSS
calculada, sin captura en navegador real en esta VM. La
animación se estrecha lo que ocupan los dos carriles
laterales; eso es lo pedido (fuera, no encima).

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
cambiar por laterales en paralelo; el bloque del recuadro
puede diferir si la portada cambia.
Metrica secundaria: flechas fuera = 2 y paginas embebidas
intactas = 12, umbral declarado.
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

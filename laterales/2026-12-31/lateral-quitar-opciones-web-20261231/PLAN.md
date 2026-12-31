# Plan lateral — quitar opciones arriba (2026-12-31)

Antonio: «quita estas tres opciones arriba para que suba el
grafic. Probar los pilotos en vivo / Leer el libro /
Tecnología para mejorar la vida de todos». En la portada
vigente «Leer el libro» ya se llama «Explícamelo».

## Objetivo

Quitar del hero de la portada, y solo de ahí, el bloque de
botones «Probar los pilotos en vivo» + «Explícamelo» y la
línea slogan «Tecnología para mejorar la vida de todos»,
para que el gráfico de movilidad suba. No se toca titular,
lead, gráfico, tarjetas, menú, pie (el slogan del pie y de
la meta descripción quedan: no son las opciones de arriba),
ni páginas embebidas.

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
  ese bloque.
- Borrado exacto y solo ese: reinsertando el bloque se
  recupera byte a byte la vista previa anterior; páginas
  embebidas intactas.
- Retorno y corrección si la puerta falla: un cambio cada
  vez, puerta sin mover, veredicto honesto.

## Puerta (declarada antes de medir)

1. Bloque fuera: «Probar los pilotos en vivo» aparece
   ≤ 0 veces y «Explícamelo» ≤ 0 veces en la vista previa;
   slogan en el hero ≤ 0 (umbral numérico: bloque ≥ 1 antes
   y ≤ 0 después) y slogan total baja exactamente en 1.
2. Identidad salvo el bloque: reinsertándolo se recupera
   byte a byte el contenido anterior; número y hash de
   páginas embebidas intactos.
3. Resto intacto: titular nuevo, lead, hero de movilidad,
   tarjetas, openPage y «WSPLang» sin guion presentes; el
   gráfico queda inmediatamente tras el lead.
4. Parche regenerable byte-idéntico y sin red externa nueva.
5. Vista previa privada actualizada y verificada por
   relectura; enlace nuevo entregado.

## Límites honestos previstos

La web pública sigue con las opciones hasta que el agente
principal aplique el parche sobre el main vigente y empuje.
Verificado por relectura y conteo exacto, sin captura en
navegador real en esta VM.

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
cambiar por laterales en paralelo; el bloque puede diferir
si la portada cambia.
Metrica secundaria: menciones «Probar los pilotos en vivo»
restantes = 0 y bloque hero = 0, umbral declarado.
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

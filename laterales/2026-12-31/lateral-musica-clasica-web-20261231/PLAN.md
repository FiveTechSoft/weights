# Plan lateral — demo música clásica que se vuelve más inteligente (2026-12-31)

Antonio: «incluye demo de musica clasica que se vuelve mas y
mas inteligente (escalas, cambios, espacios, emociones, etc)».

## Objetivo

Nueva demo en la web, en marcha al abrir, solo título
superior: un pequeño compositor clásico vivo que empieza con
una escala sencilla y, viviendo frases, reescribe sus pesos
en fórmula cerrada (ridge, sin gradientes) y gana
inteligencia visible por etapas: escala completa, cambios de
acorde, espacios (registro, saltos e intervalos amplios),
modulaciones por el círculo de quintas y emociones
(alegre, triste, calmo, tenso: modo, tempo y dinámica).
Piano y pentagrama animados, audio WebAudio al pulsar
escuchar, tarjeta y carrusel en la vista previa, parche de
página. Nombre WSPLang sin guion.

## Método

- Todo con MCP: validate_plan kind='lateral' sobre este plan
  antes de construir, más server_info y round_status de solo
  lectura. Mejora MCP propuesta si el uso revela fricción.
- Lateral fuera de la cadena: ronda 187 intacta, nada
  encolado, sin push, repo sin tocar. Parche en
  parche/docs/libro/musica-clasica.html; vista previa privada
  actualizada releyendo la vigente justo antes de escribir,
  añadiendo solo página, tarjeta y entrada de carrusel si
  existe, sin tocar las demás páginas.
- Núcleo idéntico en página y en node (core.js incrustado
  verbatim): ley clásica oculta en miniatura (forma dada);
  aprendiz con rasgos dados (grado, paso previo, pulso,
  acorde, emoción, registro) y pesos reescritos por ridge
  cerrado tras cada frase vivida; deducción en frases
  selladas nunca vividas; etapas desbloqueadas por acierto
  de validación medido, no por decoración.
- Retorno y corrección si la puerta falla: un cambio cada
  vez, puerta sin mover, veredicto honesto.

## Puerta (declarada antes de medir)

1. Deducción sellada: tras ≤240 frases vividas, acierto del
   siguiente paso ≥ 75 % en ≥ 4.000 pasos sellados nunca
   vividos; control revuelto con los mismos bytes ≤ 40 %;
   constante y cero peores.
2. Inteligencia que crece: acierto sellado final mayor que
   tras 20 frases en ≥ 25 puntos; etapas 0→4 desbloqueadas
   en orden (escala, acordes, espacios, modulación,
   emoción); emociones 4/4 en la dirección de la ley
   (tempo, dinámica, dirección melódica y modo).
3. Página en marcha al abrir, sin red, determinismo 2/2,
   regeneración byte-idéntica, 180 frames sin errores en
   node con el núcleo incrustado; solo título superior.
4. Vista previa actualizada: tarjeta y página nuevas
   presentes, hash de las demás páginas embebidas intacto,
   verificado por relectura; enlace nuevo entregado.

## Límites honestos previstos

Ley clásica construida en miniatura y rasgos dados: aprende
valores, no descubre la teoría musical ni compone como un
humano; datos simulados declarados. Audio requiere gesto
del navegador; la animación sí arranca sola. La web pública
no tendrá la demo hasta aplicar el parche sobre el main
vigente. Sin captura en navegador real en esta VM.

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
cambiar por laterales en paralelo; la ley puede no ser
representable con los rasgos dados.
Metrica secundaria: acierto sellado final, umbral declarado
≥ 75 %.
Brazos de comparacion declarados a igual coste: aprendiz
vivo, control_revuelto (pesos permutados), constante
(paso cero) y base (pesos cero).
Presupuesto de bytes a igual coste: pesos contados en
float32, mismos bytes en todos los brazos.
Controles declarados: revuelta, apagada (constante cero) y
sin memoria (base estatica). Medida en retenido_ood sellado:
frases nunca vividas, fuera de distribucion de la vida del
aprendiz. Veredicto POSITIVO solo si cruza toda la puerta;
si no, PARCIAL o NEGATIVO honesto.

# Plan lateral — ángulo aéreo diagonal por defecto en movilidad (2026-12-31)

Antonio, con captura: «usa este angulo por defecto». La
captura muestra la demo de movilidad desde arriba en
diagonal: avenida principal cruzando el encuadre en
diagonal ascendente, tejados y fachadas visibles, red de
calles a ambos lados, HUD de congestión arriba a la
izquierda y «Demo en marcha» arriba a la derecha.

## Objetivo

Que la demo abra ya en ese ángulo aéreo diagonal, sin que
Antonio tenga que arrastrar: yaw inicial ~0,78 rad y pitch
~0,82 rad (cámara alta mirando hacia abajo), objetivo sobre
la avenida principal (x=0), deriva automática pequeña
alrededor de ese ángulo (no vuelta al ángulo anterior
yaw 0,30 / pitch 0,36), arrastre y zoom libres desde ahí.

## Método

- Todo con MCP: validate_plan kind='lateral' sobre este plan
  antes de construir, más server_info y round_status de solo
  lectura. Mejora MCP propuesta si el uso revela fricción.
- Lateral fuera de la cadena: ronda 187 intacta, nada
  encolado, sin push, repo sin tocar. Parche en
  parche/docs/libro/piloto-movilidad-3d.html, generado desde
  build_page.py del lateral de calles (POSITIVO) cambiando
  solo la cámara por defecto y los textos que la describen.
- Núcleo de aprendizaje idéntico byte a byte (hash
  de92f54e…): solo cambia la cámara. Cifras selladas intactas.
- Geometría del ángulo verificada por cálculo en verify.js:
  proyección de la avenida y de una transversal sobre los
  ejes de cámara con yaw/pitch por defecto.
- Retorno y corrección si la puerta falla: un cambio cada
  vez, puerta sin mover, veredicto honesto.
- Vista previa privada actualizada con la página embebida
  idéntica por relectura, releyendo la vista previa vigente
  justo antes de escribir (otros laterales la actualizan).

## Puerta (declarada antes de medir)

1. Ángulo por defecto como la captura: yaw inicial en
   [0,70, 0,86], pitch inicial en [0,74, 0,90], objetivo
   x=0 sobre la avenida, marcador calidad:angulo-aereo-
   diagonal y texto «ángulo aéreo diagonal por defecto»;
   deriva automática acotada a ±0,06 en yaw y ±0,04 en
   pitch alrededor de ese ángulo.
2. Geometría en pantalla: con yaw/pitch por defecto, la
   avenida se proyecta en diagonal ascendente entre 25° y
   45° sobre la horizontal y una calle transversal entre
   -45° y -25°; altura de cámara sobre el objetivo al
   menos 25 unidades (vista aérea, tejados visibles).
3. Red y calidad previas conservadas: al menos 7 calles
   (1+4+2), tráfico en calles nuevas, al menos 49 rasgos
   calidad:* (48 anteriores + ángulo), WebGL antialias,
   demo en marcha al abrir (60 episodios tras 3 ticks),
   sin red.
4. Núcleo idéntico página==node==anterior y sellado (120
   nunca vividos): aprendiz R² >= 0,80, MAE <= 0,08;
   revuelto al menos 0,30 por debajo; constante <= 0,10.
5. Pesos cambian entre lotes > 0,01; determinismo 2/2.
6. Página < 160 KB, regeneración byte-idéntica, bytes=14.
7. Runtime DOM/WebGL simulados: 30 frames sin errores,
   vértices/frame >= 20.000.
8. Vista previa privada actualizada: tarjeta movilidad con
   ángulo aéreo diagonal, página embebida idéntica por
   relectura.

## Límites honestos previstos

Datos simulados declarados; red urbana procedural en WebGL
propio sin texturas fotográficas; el ángulo se verifica por
geometría calculada y runtime simulado, sin captura en
navegador real en esta VM; parche sin aplicar (sin push),
la web pública sigue con la versión anterior hasta aplicarlo.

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
Riesgos declarados antes de medir: el angulo aereo puede
tapar la avenida tras edificios o dejarla fuera del centro;
la deriva puede alejar el encuadre de la captura; el nucleo
podria alterarse al regenerar; la vista previa puede cambiar
por laterales en paralelo.
Metrica secundaria: ms mediana por frame en node <= 60 y
vertices/frame >= 20.000, umbral declarado.
Brazos de comparacion declarados a igual coste: aprendiz
vivo, control_revuelto (pesos permutados), constante (pesos
cero) y base (media estatica). Presupuesto de bytes a igual
coste: 14 B en todos los brazos, bytes contados.
Controles declarados: revuelta, apagada (constante cero) y
sin memoria (base estatica). Medida en retenido_ood sellado:
120 episodios nunca vividos, fuera de distribucion de la
vida del aprendiz. Veredicto POSITIVO solo si cruza toda la
puerta; si no, PARCIAL o NEGATIVO honesto.

# Plan lateral — más calles en la demo de movilidad (2026-12-31)

Antonio: «añade mas calles en la demo de mobilidad» y «calle
principal enfocada por defecto movilidad».

## Objetivo

La demo actual (lateral-movilidad-calidad-web, POSITIVO 8/8)
es una sola avenida WebGL. Convertirla en una red urbana:
avenida principal + calles transversales con cruces reales +
calles paralelas laterales, con tráfico circulando también por
las calles nuevas. La cámara por defecto enfoca la calle
principal (centrada, protagonista), con la red visible a los
lados; arrastre y zoom siguen libres.

## Método

- Todo con MCP: validate_plan kind='lateral' sobre este plan
  antes de construir, más server_info y round_status de solo
  lectura. Mejora MCP propuesta si el uso revela fricción.
- Lateral fuera de la cadena: ronda 187 intacta, nada
  encolado, sin push, repo sin tocar. Parche en
  parche/docs/libro/piloto-movilidad-3d.html.
- Núcleo de aprendizaje idéntico byte a byte (hash
  de92f54e…): solo cambia la escena. Cifras selladas intactas.
- Retorno y corrección si la puerta falla: un cambio cada
  vez, puerta sin mover, veredicto honesto.
- Vista previa privada actualizada con la página embebida
  idéntica por relectura.

## Puerta (declarada antes de medir)

1. Red de calles: al menos 7 calles en total (1 avenida
   principal + al menos 4 transversales + 2 paralelas), con
   cruces, aceras, marcas viales, pasos de cebra y farolas en
   las calles nuevas; marcadores calidad:calles-* presentes.
2. Tráfico en calles nuevas: coches circulando por las
   transversales y paralelas (dinámicos, con faros/pilotos),
   sin errores de runtime en 30 frames.
3. Calle principal enfocada por defecto: objetivo de cámara
   sobre la avenida (x=0), yaw inicial pequeño (avenida
   centrada y protagonista), deriva automática acotada sin
   perder el foco principal; marcador calidad:foco-principal.
4. Calidad previa conservada: al menos 41 rasgos
   calidad:* anteriores presentes, WebGL antialias, demo en
   marcha al abrir (60 episodios tras 3 ticks), sin red.
5. Núcleo idéntico página==node==anterior y sellado (120
   nunca vividos): aprendiz R² >= 0,80, MAE <= 0,08;
   revuelto al menos 0,30 por debajo; constante <= 0,10.
6. Pesos cambian entre lotes > 0,01; determinismo 2/2.
7. Página < 160 KB, regeneración byte-idéntica, bytes=14.
8. Runtime DOM/WebGL simulados: 30 frames sin errores,
   vértices/frame >= 20.000.
9. Vista previa privada actualizada: tarjeta movilidad,
   página embebida idéntica por relectura.

## Límites honestos previstos

Datos simulados declarados; red urbana procedural en WebGL
propio sin texturas fotográficas; sin captura en navegador
real en esta VM; parche sin aplicar (sin push), la web
pública sigue con la versión anterior hasta aplicarlo.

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
Riesgos declarados antes de medir: las calles nuevas pueden
tapar la avenida o romper el rendimiento (vertices/frame y
ms/frame); la camara por defecto puede perder el foco
principal; el nucleo podria alterarse al regenerar.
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

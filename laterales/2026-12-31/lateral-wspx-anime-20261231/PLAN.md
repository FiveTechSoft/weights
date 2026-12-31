# Lateral: wspx-anime con WSP-Lang (2026-12-31)

Antonio el 2026-12-31: «Podemos tener esto con wsplang?» sobre
https://ritik.io/blog/art-of-weight-space-programming/ ,
https://github.com/RITIK-12/wspx-anime ,
https://huggingface.co/ritik12/wspx-anime-wan2.2-i2v y
https://github.com/RITIK-12/wspx .

Fuera de la cadena, sin tocar la ronda 187, ronda 187 intacta,
sin push, sin commit ni push, nada encolado, la cadena elige.
Licencia y procedencia primero: blog, repos y pesos se leen como
fuente; no se copia codigo ni se descargan/ejecutan pesos de
terceros en esta miniatura. Reimplementacion propia de la idea.
MCP real del repo (engine/wsplang_mcp_server.py) por stdio con
validate_plan kind='lateral' antes de medir, mas server_info y
round_status de solo lectura: mcp. Checkpoint: results.json
reanudable por bloques (fuentes, miniatura, controles).
Presupuesto de bytes: artefacto de la miniatura <= 4096 bytes
de pesos editados que viajan; igual presupuesto para controles.
Riesgos: confundir miniatura sintetica con Wan2.2 real, estilo
con contenido, una sola semilla/foto en la fuente, evaluacion no
ciega, coste H100 no disponible, licencia de fotos distinta de
la del codigo/pesos. Parada declarada: si no se puede verificar
licencia o mecanismo en fuente primaria, se declara no
verificado y no se inventa; negativo si la miniatura no cruza.
Retorno y correccion: si una clausula no cruza, volver al
ultimo positivo, cambiar una cosa con puerta nueva declarada
antes y repetir sin mover esta puerta.

## Pregunta y metodo

1. Leer blog completo, README de wspx-anime y wspx, y model card
   HF: que se edito, como, coste, controles, limites, licencia.
2. Contrastar con WSP-Lang local: safetensors, imprint_batch /
   minimos cuadrados cerrados, state_bridge, placebo de misma
   norma, bench sellado, MCP. Separar ya existe / falta.
3. Miniatura propia viable en CPU: encoder visual sintetico de
   seis tensores convolucionales (solo rebanada temporal actual),
   foto -> rasgos; dibujo objetivo generado por el propio mundo
   (posterizado + contorno), alineado por construccion; ajuste
   secuencial por minimos cuadrados regularizados, sin gradiente,
   sin entrenar el decodificador/generador, que queda intacto.
4. Sellado ood: escenas nunca usadas en el ajuste, formas y
   colores nuevos. Controles: base sin editar, estadistica
   global, correspondencia revuelta dentro de vecindario,
   placebo aleatorio de misma norma y constante. Control
   revuelto y constante obligatorios. Metrica secundaria:
   bytes que viajan. Umbral de metrica secundaria declarado:
   <= 4096 bytes editados.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo: (a) fuentes y licencias verificadas;
(b) en sellado ood el brazo alineado reduce la distancia de
rasgos al dibujo >= 50 % frente a base; (c) supera en >= 20
puntos porcentuales de reduccion a estadistica global, placebo
de misma norma y constante; (d) contenido preservado: error de
centroide de la forma <= 1,0 pixel medio y no peor que base en
mas de 0,25 pixeles; (e) solo cambian los seis tensores y solo
su rebanada actual, decodificador byte-identico; (f) bytes
editados <= 4096. PARCIAL si (a) y (b) sin alguna de (c)-(f).
NEGATIVO si no (b). La correspondencia revuelta se reporta sin
exigir que pierda: en la fuente tambien funciono en parte.

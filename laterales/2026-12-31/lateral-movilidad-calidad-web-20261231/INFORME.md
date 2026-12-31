# Movilidad gráficos de alta calidad web — POSITIVO (2026-12-31)

Antonio: «mejora mucho los graficos de movilidad, tienen muy
poca calidad». Todo con MCP: `validate_plan` kind='lateral'
17/17 antes de construir, más `server_info` y `round_status`
de solo lectura. Ronda 187 intacta, nada encolado, sin push,
repo sin tocar en este lateral.

## Qué cambió (el salto de calidad)

La página anterior era canvas 2D con polígonos planos pintados
por profundidad. La nueva es **WebGL real** en
`parche/docs/libro/piloto-movilidad-3d.html` (52.866 B, sin red,
sin librerías):

- **Iluminación por píxel** en shader propio: difusa con
  envoltura, especular Blinn, luz hemisférica, niebla
  atmosférica exponencial y corrección gamma.
- **Texturas procedurales en el fragment shader**: asfalto con
  ruido y motas que se oscurece y refleja con lluvia, fachadas
  con retícula de ventanas encendidas por hash (más luz con
  evento/hora punta) y locales en planta baja, aceras con
  losas y juntas, césped, follaje moteado, cristal con
  Fresnel, charcos espejo y pintura metalizada de coches.
- **Cielo shader**: degradado de atardecer que oscurece con la
  hora punta, sol con disco y halo, estrellas al anochecer;
  nubes suaves a la deriva, pájaros, skyline entre niebla.
- **Geometría 3D real**: edificios con parapeto, balcones con
  barandilla y plantas, locales con escaparate, rótulo
  emisivo y toldo, antenas con baliza; árboles con copa
  esférica en capas; farolas con halo, charco de luz y
  reflejo en mojado; semáforos que ciclan y detienen el
  tráfico; coches con cabina acristalada, espejos, parrilla,
  matrícula, ruedas cilíndricas con buje y marca de giro,
  faros con cono de luz aditivo, pilotos de freno,
  intermitentes y escape; bus con ventanillas iluminadas;
  peatones articulados (paraguas si llueve), ciclista con
  casco; conos y barrera de obras; lluvia con rachas,
  salpicaduras y charcos; sombras suaves bajo todo.
- **Holograma de pesos** flotando sobre la acera: las 7 barras
  crecen en la escena conforme el modelo aprende.
- **Antialiasing + devicePixelRatio hasta 2**, cámara
  arrastrable con zoom y deriva automática, demo en marcha al
  abrir (vive episodios sola reescribiendo pesos), mensaje
  honesto si el navegador no ofrece WebGL.
- **Rendimiento**: geometría estática en buffers GPU subidos
  una sola vez; por frame solo se reconstruye lo dinámico.
  167.934 vértices/frame, mediana 11 ms/frame de CPU en node
  (sin GPU; en navegador el dibujo va a la GPU). La primera
  versión tardaba ~6 s/frame en node: retorno y corrección con
  buffers preasignados, plantillas de esfera/cilindro y caché
  estática, sin mover la puerta.

El aprendizaje es exactamente el mismo núcleo ya medido
(hash idéntico de92f54e…): 7 pesos, 14 bytes, ridge cerrado,
datos simulados declarados. La calidad no maquilla cifras.
Frase de Antonio y slogan en página.

## Puerta (declarada en PLAN.md antes de medir)

1. Página sin red, WebGL antialias, cámara yaw/pitch + zoom,
   6 deslizadores, botón vivir, pesos visibles, demo en
   marcha (60 episodios tras 3 ticks): SÍ.
2. Calidad ≥30 rasgos por marcador: 41/41: SÍ.
3. Núcleo idéntico página==node==anterior y sellado (120
   nunca vividos): aprendiz R² 0,9857 ≥0,80, MAE 0,0153 ≤0,08;
   revuelto 0,5378; constante −8,609; base −0,057: SÍ.
4. Pesos cambian entre lotes: 0,0279 > 0,01: SÍ.
5. Determinismo 2/2 en node: SÍ.
6. Página 52.866 B < 160 KB, regeneración byte-idéntica
   (sha256 51098246…), bytes=14, I=32,0: SÍ.
7. Runtime con DOM/WebGL simulados: 30 frames sin errores,
   167.934 vértices/frame ≥20.000, mediana 11 ms/frame: SÍ.
8. Vista previa privada actualizada: tarjeta «Piloto
   Movilidad alta calidad 3D», página embebida idéntica por
   relectura: SÍ.

Veredicto: POSITIVO 8/8.

Vista previa privada (caduca 2027-01-02; cualquiera con el
enlace puede abrirlo, no compartir; puede descargarse en vez
de abrirse: abrir desde Descargas):
https://muse.ai/files/1206987052509189/1081703204945029/2xm1vbdiwr3uh2gfmvp3megs/web-nueva-wsplang-preview.html

## Límites honestos

Datos simulados declarados, ley lineal construida, rasgos
dados: no es tráfico real de calle. WebGL propio sin texturas
fotográficas; sin captura en navegador real en esta VM
(runtime y vértices verificados en node con GL simulado que
cuenta dibujos; shaders GLSL ES 1.0 estándar revisados a
mano, sin validador GLSL disponible). Parche sin aplicar en
este lateral (sin push): la web pública sigue con la versión
anterior hasta que el agente principal lo aplique.
Siguiente pieza sin encolar: aplicar al repo y avisar.

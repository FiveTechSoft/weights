# Movilidad: ángulo aéreo diagonal por defecto — POSITIVO (2026-12-31)

Antonio, con captura: «usa este angulo por defecto». Todo
con MCP: `validate_plan` kind='lateral' 17/17 antes de
construir, más `server_info` y `round_status` de solo
lectura (ronda 187 última, siguiente 188, consistente).
Ronda 187 intacta, nada encolado, sin push, repo sin tocar
en este lateral.

## Qué cambió

La demo abría casi de frente (yaw 0,30, pitch 0,36). Ahora
abre en el ángulo de la captura, en
`parche/docs/libro/piloto-movilidad-3d.html` (61.563 B,
sin red, sin librerías):

- **Ángulo aéreo diagonal por defecto**: yaw 0,78 rad,
  pitch 0,82 rad (cámara alta, ~38 unidades sobre el
  objetivo, mirando hacia abajo), objetivo sobre la avenida
  principal (x=0, z=-12), radio 52. La avenida cruza el
  encuadre en diagonal ascendente y se ven tejados,
  fachadas y la red de calles a ambos lados, como en la
  captura.
- **Deriva pequeña alrededor de ese ángulo** (yaw ±0,05,
  pitch ±0,03): la demo en marcha no vuelve al ángulo
  anterior ni pierde el encuadre diagonal.
- Arrastre y zoom libres desde ahí (pitch al arrastrar
  hasta 1,25 para poder subir aún más).
- Textos y badge actualizados («Ángulo aéreo diagonal»),
  marcador `calidad:angulo-aereo-diagonal`.
- Todo lo demás intacto: red de 7 calles con cruces y
  tráfico, WebGL antialias DPR, iluminación por píxel,
  texturas procedurales, sombras, niebla, lluvia, peatones,
  ciclista, bus, holograma de pesos y demo en marcha.

El aprendizaje es exactamente el mismo núcleo ya medido
(hash idéntico de92f54e…): 7 pesos, 14 bytes, ridge
cerrado, datos simulados declarados. Frase de Antonio y
slogan en página.

## Puerta (declarada en PLAN.md antes de medir)

1. Ángulo por defecto yaw 0,78 / pitch 0,82, objetivo x=0,
   marcador y texto, deriva acotada: SÍ.
2. Geometría en pantalla: avenida proyectada a 36,5° sobre
   la horizontal (puerta 25–45°), transversal a −35,9°
   (puerta −45…−25°), altura de cámara 38,0 ≥ 25: SÍ.
3. Red/calidad previas: 7 calles (1+4+2), tráfico en
   calles nuevas, 49/49 rasgos calidad:* (48 + ángulo),
   demo en marcha (60 episodios tras 3 ticks), sin red: SÍ.
4. Núcleo idéntico y sellado: aprendiz R² 0,9857 ≥0,80,
   MAE 0,0153 ≤0,08; revuelto 0,5378; constante −8,609;
   base −0,057: SÍ.
5. Pesos cambian 0,0279 > 0,01; determinismo 2/2: SÍ.
6. Página 61.563 B < 160 KB, regeneración byte-idéntica
   (sha256 a47f616b… dos veces), bytes=14, I=32,0: SÍ.
7. Runtime DOM/WebGL simulados: 30 frames sin errores,
   403.878 vértices/frame, mediana 7 ms/frame en node: SÍ.
8. Vista previa privada actualizada: tarjeta «Piloto
   Movilidad ángulo aéreo diagonal 3D», página embebida
   idéntica por relectura: SÍ.

Veredicto: POSITIVO (puerta 8/8 en verify.js).

Vista previa privada (caduca 2027-01-02; cualquiera con el
enlace puede abrirlo, no compartir; puede descargarse en vez
de abrirse: abrir desde Descargas):
https://muse.ai/files/1206987052509189/1556564139734001/grflqattdvxm44usdtx6wab6/web-nueva-wsplang-preview.html

## Límites honestos

Datos simulados declarados, ley lineal construida, rasgos
dados: no es tráfico real de calle. Red urbana procedural en
WebGL propio sin texturas fotográficas; el ángulo se verifica
por geometría calculada (proyección de ejes) y runtime en
node con GL simulado, sin captura en navegador real en esta
VM. Parche sin aplicar en este lateral (sin push): la web
pública sigue con la versión anterior hasta que el agente
principal lo aplique. Siguiente pieza sin encolar: aplicar
al repo y avisar.

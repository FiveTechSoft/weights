# Movilidad: más calles + avenida principal enfocada — POSITIVO (2026-12-31)

Antonio: «añade mas calles en la demo de mobilidad» y «calle
principal enfocada por defecto movilidad». Todo con MCP:
`validate_plan` kind='lateral' 17/17 antes de construir, más
`server_info` y `round_status` de solo lectura. Ronda 187
intacta, nada encolado, sin push, repo sin tocar en este
lateral.

## Qué cambió

La demo era una sola avenida WebGL. Ahora es una **red de 7
calles** en `parche/docs/libro/piloto-movilidad-3d.html`
(61.316 B, sin red, sin librerías):

- **Avenida principal enfocada por defecto**: objetivo de
  cámara sobre la avenida (x=0, z=-14), yaw inicial 0,30 con
  deriva automática acotada (±0,10) que nunca pierde el foco
  principal; la red se ve a los lados y el arrastre/zoom
  siguen libres.
- **4 calles transversales** (z=-56, -24, 26, 58) cruzando la
  avenida y las paralelas: calzada de asfalto procedural,
  aceras por tramos sin invadir la avenida, bordillos, línea
  central discontinua, bordes, pasos de cebra junto a la
  avenida, flechas de carril, farolas con halo y señales de
  calle en las esquinas de cada cruce.
- **2 calles paralelas** (x=±30): calzada, aceras, bordillos,
  marcas discontinuas que se interrumpen en los cruces y
  farolas.
- **Manzanas reales**: los edificios se generan por manzana
  entre transversales (ninguno invade una calle) y hay una
  fila trasera mirando a cada paralela; árboles en las aceras
  de transversales y paralelas, fuera de los cruces.
- **Tráfico en las calles nuevas**: 40 coches circulando por
  transversales y paralelas (carrocería, cabina, ruedas,
  faros con halo, pilotos de freno, sombra, charco de luz);
  los transversales ceden en el cruce y paran antes de la
  avenida cuando ésta tiene verde. Semáforos en los 4 cruces.
- Todo lo anterior se conserva: WebGL antialias DPR,
  iluminación por píxel, texturas procedurales, sombras,
  niebla, lluvia con reflejos, peatones, ciclista, bus,
  holograma de pesos y demo en marcha al abrir.

El aprendizaje es exactamente el mismo núcleo ya medido
(hash idéntico de92f54e…): 7 pesos, 14 bytes, ridge cerrado,
datos simulados declarados. Frase de Antonio y slogan en
página.

## Puerta (declarada en PLAN.md antes de medir)

1. Red ≥7 calles (1+4+2) con cruces/aceras/marcas/cebras/
   farolas: calles_total=7, transversales=4, paralelas=2: SÍ.
2. Tráfico en calles nuevas sin errores en 30 frames: SÍ.
3. Calle principal enfocada por defecto (objetivo x=0, yaw
   0,30±0,10, marcador foco-principal): SÍ.
4. Calidad previa: 48/48 rasgos calidad:* (41 anteriores +
   7 nuevos), demo en marcha (60 episodios tras 3 ticks),
   sin red: SÍ.
5. Núcleo idéntico y sellado: aprendiz R² 0,9857 ≥0,80,
   MAE 0,0153 ≤0,08; revuelto 0,5378; constante −8,609;
   base −0,057: SÍ.
6. Pesos cambian 0,0279 > 0,01; determinismo 2/2: SÍ.
7. Página 61.316 B < 160 KB, regeneración byte-idéntica
   (sha256 5c70d4cf…), bytes=14, I=32,0: SÍ.
8. Runtime DOM/WebGL simulados: 30 frames sin errores,
   403.878 vértices/frame, mediana 5 ms/frame en node: SÍ.
9. Vista previa privada actualizada: tarjeta «Piloto
   Movilidad red de calles 3D», página embebida idéntica por
   relectura: SÍ.

Veredicto: POSITIVO (puerta 8/8 en verify.js, con c2
extendida a calles+foco+tráfico).

Vista previa privada (caduca 2027-01-02; cualquiera con el
enlace puede abrirlo, no compartir; puede descargarse en vez
de abrirse: abrir desde Descargas):
https://muse.ai/files/1206987052509189/1511177734477833/zs0tsg7bqwlymvluxr62me6k/web-nueva-wsplang-preview.html

## Límites honestos

Datos simulados declarados, ley lineal construida, rasgos
dados: no es tráfico real de calle. Red urbana procedural en
WebGL propio sin texturas fotográficas; sin captura en
navegador real en esta VM (runtime y vértices verificados en
node con GL simulado). Parche sin aplicar en este lateral
(sin push): la web pública sigue con la versión anterior
hasta que el agente principal lo aplique. Siguiente pieza sin
encolar: aplicar al repo y avisar.

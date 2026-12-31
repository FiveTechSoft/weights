# Movilidad mucho más realismo web — POSITIVO (2026-12-31)

Antonio: «dale mucho mas realismo al ejemplo vivo de movilidad»
y «abrir web demo interactiva en marcha dinamismo». Todo con
MCP: `validate_plan` kind='lateral' 17/17 antes de construir,
más `server_info` y `round_status` de solo lectura. Ronda 187
intacta, nada encolado, sin push, repo sin tocar.

## Qué se hizo

`parche/docs/libro/piloto-movilidad-3d.html` (34.519 B, sin red,
sin librerías): avenida al atardecer en 3D propio sobre canvas,
**ya en marcha al abrirla**: el tráfico fluye y el modelo vive
20 episodios cada 1,5 s reescribiendo sus 7 pesos delante de ti
(botón «Parar automático» para pausarla; ciclo se reinicia a
los 480 episodios). Cámara con balanceo y zoom suaves hasta que
la arrastras; rueda para acercar.

Realismo añadido (23 rasgos verificables por marcador): cielo
degradado al atardecer que oscurece con la hora punta, sol bajo
con halo, nubes en deriva, pájaros, skyline lejano con niebla,
edificios con fachadas de colores reales, balcones, locales con
escaparate y rótulo, ventanas que se encienden con evento/hora,
árboles, aceras con losas y bordillos, carril bici, flechas,
pasos de cebra, semáforos que ciclan (verde/ámbar/rojo) y
detienen de verdad a los coches, farolas con brazo halo y
charco de luz, coches con cabina acristalada, ruedas que giran
con radios, cono de luz de faros, pilotos de freno que se
encienden al frenar, intermitentes, bus con ventanillas
iluminadas y letrero, parada de bus con marquesina, peatones
caminando con balanceo de brazos y piernas, ciclista pedaleando
con casco, señales de límite, conos con banda blanca y balizas
de obras, lluvia con salpicaduras, charcos y reflejos verticales
de farolas y faros en asfalto mojado, sombras suaves.

El aprendizaje es exactamente el mismo núcleo ya medido
(hash idéntico de92f54e…): 7 pesos, 14 bytes, ridge cerrado,
datos simulados declarados. El realismo no maquilla cifras.
Frase de Antonio y slogan en página.

## Puerta (declarada en PLAN.md antes de medir)

1. Página sin red, canvas 3D arrastrable + zoom, 6
   deslizadores, botón vivir, pesos visibles: SÍ.
2. Realismo ≥18 rasgos por marcador: 23/23: SÍ.
3. Núcleo idéntico página==node==anterior y sellado (120
   nunca vividos): aprendiz R² 0,9857 ≥0,80, MAE 0,0153 ≤0,08;
   revuelto 0,5378; constante −8,609; base −0,057: SÍ.
4. Pesos cambian entre lotes: 0,0279 > 0,01: SÍ.
5. Determinismo 2/2 en node: SÍ.
6. Página 34.519 B < 90 KB, regeneración byte-idéntica
   (sha256 8a949619…), bytes=14, I=32,0: SÍ.
7. Vista previa privada actualizada: tarjeta «Piloto
   Movilidad realista 3D», página embebida idéntica por
   relectura: SÍ.
Extra: ejecución con DOM/canvas simulados, 150 frames sin
errores y demo automática viviendo episodios (60 tras 3 ticks).

Veredicto: POSITIVO 7/7.

## Límites honestos

Datos simulados declarados, ley lineal construida, rasgos
dados: no es tráfico real de calle. Render 3D propio en canvas
sin WebGL ni texturas fotográficas; sin captura en navegador
real (sintaxis y runtime verificados en node con stubs).
Parche sin aplicar hasta el cierre de la ronda 187: la web
pública sigue antigua; esto se ve en la vista previa privada.
Siguiente pieza sin encolar: aplicar al cierre 187 junto al
resto de la web nueva.

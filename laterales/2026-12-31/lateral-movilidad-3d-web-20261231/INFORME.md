# Movilidad 3D llamativo web — POSITIVO (2026-12-31)

Antonio: «el ejemplo de movilidad es 2D, lo queremos 3D y muy
llamativo». Todo con MCP: `validate_plan` kind='lateral' 17/17
antes de construir (tras añadir la cláusula de bytes que el MCP
echó en falta), más `server_info` y `round_status` de solo
lectura. Ronda 187 intacta, nada encolado, sin push, repo sin tocar.

## Qué se hizo

`parche/docs/libro/piloto-movilidad-3d.html` (18.575 B, sin red,
sin librerías): ciudad nocturna en 3D propio sobre canvas —
proyección con perspectiva, cámara yaw/pitch arrastrable (con
balanceo suave hasta que la tocas), edificios con ventanas
encendidas, farolas con halo, carretera con carriles, coches y
bus con volumen, sombra, faros y pilotos. La escena obedece a
los rasgos: la lluvia cae si subes «Lluvia», aparecen conos si
subes «Obras», se encienden más ventanas con «Evento», y la
densidad y velocidad del tráfico siguen la congestión predicha
por el modelo vivo. Frase de Antonio en la página: «Un modelo
estático de IA está muerto. Los modelos de IA nuestros están
vivos.» Slogan: «Tecnología para mejorar la vida de todos».

El aprendizaje es exactamente el mismo núcleo ya medido del
piloto 2D (`core.js` verbatim entre marcadores
CORE-BEGIN/CORE-END, hash idéntico): 7 pesos, 14 bytes, ridge
cerrado tras cada lote de 20 episodios, datos simulados
declarados. Pasar a 3D no maquilla ninguna cifra.

## Puerta (declarada en PLAN.md antes de medir)

1. Página sin red (solo enlace GitHub), canvas 3D yaw/pitch
   arrastrable, 6 deslizadores, botón «Vivir 20 episodios»,
   pesos visibles: SÍ.
2. Núcleo idéntico página==node (hash igual) y sellado
   (120 episodios nunca vividos): aprendiz R² 0,9857 ≥ 0,80,
   MAE 0,0153 ≤ 0,08; revuelto R² 0,5378 ≤ aprendiz − 0,30;
   constante R² −8,609 ≤ 0,10; base (media) R² −0,057: SÍ,
   mismas cifras que el piloto 2D.
3. Pesos cambian entre lotes: distancia 0,0279 > 0,01: SÍ.
4. Determinismo 2/2 en node: SÍ.
5. Página 18.575 B < 60 KB, regeneración byte-idéntica
   (sha256 28279d57… dos veces), bytes=14, I=32,0: SÍ.
6. Vista previa privada actualizada: tarjeta «Piloto Movilidad
   3D», página embebida idéntica a la del parche por relectura: SÍ.

Veredicto: POSITIVO 6/6.

## Límites honestos

Datos simulados declarados, ley lineal construida, rasgos
dados: no es tráfico real de calle. Render 3D propio en canvas
sin WebGL; sin captura en navegador real (JS verificado con
`node --check` y núcleo ejecutado en node). Parche sin aplicar
hasta el cierre de la ronda 187: la web pública sigue antigua;
esto se ve en la vista previa privada. Siguiente pieza sin
encolar: aplicar al cierre 187 junto al resto de la web nueva.

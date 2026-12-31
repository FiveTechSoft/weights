# Lateral: foto animada elaborada tipo wspx, no infantil (2026-12-31)

Antonio el 2026-12-31: «mejora el ejemplo de la foto animada, se ve muy
infantil. usa una imagen mucho mas elaborada como en wspx». Sustituir la
escena de palitos por una imagen cinematográfica elaborada: ciudad costera
al atardecer con arquitectura detallada, mar con reflejos, tranvía,
peatones con silueta y ropa, vegetación, nubes estratificadas, grano y
viñeta; panel editado con look pintado (pinceladas, contorno, paleta
cálida) y placebo misma norma, sincronizados y en marcha al abrir.

Fuera de la cadena, sin tocar la ronda 187, ronda 187 intacta, sin push,
sin commit ni push, nada encolado, la cadena elige. Licencia y procedencia
primero: wspx/wspx-anime (Apache-2.0) solo referencia visual; no se copia
codigo ni imagenes ni pesos de terceros, todo es reimplementacion propia
procedural con escena sintetica declarada. MCP real del repo
(engine/wsplang_mcp_server.py) por stdio con validate_plan kind='lateral'
antes de construir, mas server_info y round_status de solo lectura: mcp.
Checkpoint: results.json reanudable por bloques (pagina, verificacion,
preview). Presupuesto de bytes: parche <= 262144 bytes de codigo+docs;
igual presupuesto para controles. Riesgos: fingir Wan/anime real cuando es
miniatura CPU sintetica, placebo que parezca edicion buena, pagina que no
arranque sola, cifras no selladas como selladas, detalle que degrade fps.
Parada declarada: si la pagina no verifica en node o el placebo iguala al
editado, parcial sin maquillar. Retorno y correccion: si una clausula no
cruza, volver al ultimo positivo, cambiar una cosa con puerta nueva
declarada antes y repetir sin mover esta puerta.

## Piezas del parche (parche/, espejo de rutas del repo)

1. docs/libro/foto-animada.html — demo sin red, tres paneles sincronizados
   base/editado/placebo de una escena elaborada procedural (no infantil):
   >= 25 rasgos de detalle declarados y contados en verificacion
   (arquitectura con ventanas/balcones/toldos, faro, tranvia, peatones
   vestidos, arboles con copa multicapa, mar con reflejos y espuma,
   nubes, montanas con niebla, pajaros, farolas, grano, vineta).
   Pesos reescribiendose por fit_tensor_closed_form sin gradiente,
   intensidad y pausa, slogan y frase de Antonio, limites honestos.
2. Nucleo JS determinista verificable en node: pagina==node por hash.
3. Cifras selladas ya medidas citadas sin inventar: 99,9 % con estructura
   frente a placebo -98,7 %; encoder aleatorio 3,28 % negativo honesto.
   Metrica de la pagina en retenido OOD: escenas selladas fuera de
   distribucion no usadas al ajustar.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo: (a) validate_plan MCP ok antes de construir; (b) pagina
sin red, demo en marcha al abrir, tres paneles sincronizados, pesos
reescribiendose y >= 25 rasgos de detalle elaborados presentes en el
codigo de dibujo (sin figura de palitos); (c) nucleo identico
pagina==node por hash, determinismo 2/2, >= 150 frames sin errores en
node; (d) editado mas cerca del objetivo que base y placebo, placebo
misma norma, controles revuelto y constante peores; (e) limites honestos
visibles: miniatura CPU, escena sintetica, no Wan, sin GPU; (f) vista
previa actualizada con la pagina embebida verificada por relectura;
(g) sin tocar ronda 187, tests hash ni workflows, sin
data/nanowsp_key.npz. PARCIAL si falta una clausula de (b)-(f). NEGATIVO
si (c) y (d) fallan a la vez. Control revuelto y constante obligatorios.
Metrica secundaria: bytes de parche <= 262144. Umbral de metrica
secundaria declarado: <= 262144 bytes.

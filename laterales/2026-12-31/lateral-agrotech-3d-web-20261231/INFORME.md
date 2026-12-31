# Piloto Agrotech 3D alta calidad web — POSITIVO (2026-12-31)

Antonio: «Igual para Piloto Agrotech». Todo con MCP real:
`validate_plan` kind='lateral' 17/17 antes de construir, más
`server_info` y `round_status` de solo lectura (ronda 187
intacta, nada encolado, sin push).

Fácil: el piloto agro ya es un invernadero 3D de alta calidad
con la demo en marcha nada más abrir: arcos de cristal con
reflejos y malla de sombra, ventiladores que giran según la
temperatura, hileras de cultivo con hojas y frutos que se
mecen con el viento, suelo con surcos y grietas según lo seco
que esté, goteo y aspersores con arcoíris tenue según el riego
que predice el modelo vivo, niebla de humedad, tanque con
nivel, tuberías, sensores con LED, abejas, sol y nubes.
Arrastras para girar, rueda para acercar, 6 deslizadores de
clima y pesos visibles reescribiéndose episodio a episodio.
Frase en página: «Un modelo estático de IA está muerto. Los
modelos de IA nuestros están vivos.» Slogan: «Tecnología para
mejorar la vida de todos».

Verificado sin maquillar (`verify.js`, puerta de PLAN.md):
núcleo idéntico byte a byte al piloto agro anterior (hash
página==node==core.js), sellado 120 episodios nunca vividos
R² **0,983** y error 0,015 frente a revuelto −1,333, media
estática −0,001 y cero −9,110; 14 bytes, I=165,4; pesos se
mueven entre lotes 0,0247; determinismo 2/2; 25 marcadores de
calidad; página 20.361 B sin red; regeneración byte-idéntica;
scripts parsean en node. Vista previa privada actualizada:
tarjeta «Piloto Agrotech 3D» con la página embebida idéntica
al parche (relectura en `update_preview.py`).

Enlace privado actualizado:
https://muse.ai/files/1206987052509189/1511794557581830/moo23lzxx0mlwdui26w9y42k/web-nueva-wsplang-preview.html
Caduca el 2027-01-02; cualquiera con el enlace puede abrirlo,
no compartir. Puede descargarse en vez de abrirse: abrirlo
desde Descargas.

Límite honesto: datos simulados declarados, ley lineal
construida, rasgos dados, render 3D propio en canvas sin
WebGL ni texturas fotográficas, sin captura en navegador
real; parche sin aplicar al repo (sin push, como se pidió).

Artefactos: `parche/docs/libro/piloto-agrotech-3d.html`,
`build_page.py`, `verify.js`, `update_preview.py`,
`results.json`, `PLAN.md`, `mcp_validate.json`.

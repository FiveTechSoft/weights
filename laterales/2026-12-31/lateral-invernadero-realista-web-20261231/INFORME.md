# Invernadero realista web — POSITIVO (2026-12-31)

Antonio: «mejora el grafico de El invernadero que aprende su
clima, hazlo mas realista». Todo con MCP real:
`validate_plan` kind='lateral' 17/17 antes de construir, más
`server_info` y `round_status` de solo lectura (ronda 187
intacta, nada encolado, sin push).

Fácil: el invernadero ya parece un invernadero de verdad y
se abre en marcha —cristal con paneles, marco de aluminio,
condensación con gotitas que escurren y reflejo especular,
ventilación cenital que abre con el calor, pantalla térmica,
tomateras con hilos tutores, hojas compuestas dentadas,
flores amarillas y racimos de tomates madurando con brillo,
sacos de sustrato con perlita, pasillo de hormigón con
charcos que reflejan, nebulización cenital con partículas,
goteo con goteros, tanque con bomba, filtros y manómetro,
ventiladores con rejilla y aspas desenfocadas, abejas
polinizadoras, rayos de sol volumétricos, sombras
proyectadas, primer plano desenfocado, viñeta y grano—.
Arrastras para girar, rueda para acercar, 6 deslizadores de
clima y pesos visibles reescribiéndose episodio a episodio.
Frase en página: «Un modelo estático de IA está muerto. Los
modelos de IA nuestros están vivos.» Slogan: «Tecnología
para mejorar la vida de todos».

Verificado sin maquillar (`verify.js`, puerta de PLAN.md):
núcleo idéntico byte a byte al piloto agro anterior (hash
página==node==core.js), sellado 120 episodios nunca vividos
R² **0,983** y error 0,015 frente a revuelto −1,333, media
estática −0,001 y cero −9,110; 14 bytes, I=165,4; pesos se
mueven entre lotes 0,0247; determinismo 2/2; 51 rasgos de
realismo; 150 frames dibujados sin errores en node con stub
de DOM/canvas (39.536 operaciones de canvas/frame); página
32.933 B sin red; regeneración byte-idéntica. Vista previa
privada actualizada: tarjeta «Piloto Agrotech — invernadero
realista» con la página embebida idéntica al parche
(relectura en `update_preview.py`).

Enlace privado actualizado:
https://muse.ai/files/1206987052509189/1191119250226873/sbbawnnnph0qs6zd08cyf0c6/web-nueva-wsplang-preview.html
Caduca el 2027-01-02; cualquiera con el enlace puede abrirlo,
no compartir. Puede descargarse en vez de abrirse: abrirlo
desde Descargas.

Límite honesto: datos simulados declarados, ley lineal
construida, rasgos dados, render realista propio en canvas
sin WebGL ni texturas fotográficas, sin captura en navegador
real; parche sin aplicar al repo (sin push, como se pidió).

Artefactos: `parche/docs/libro/piloto-agrotech-3d.html`,
`build_page.py`, `verify.js`, `update_preview.py`,
`results.json`, `PLAN.md`, `mcp_validate.json`.

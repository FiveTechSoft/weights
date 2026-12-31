# Informe lateral — flechas fuera del recuadro (2026-12-31)

**Veredicto: POSITIVO, todo con MCP** (`validate_plan`
kind='lateral' 17/17 antes de construir, más `server_info`
y `round_status` de solo lectura; ronda 187 intacta, nada
encolado, sin push).

Fácil: las flechas ‹ › ya no están encima de la animación.
Antes iban superpuestas (`position:absolute;left:14px` /
`right:14px` dentro del contenedor del iframe); ahora la
portada es una fila flex: flecha anterior en su carril
lateral izquierdo, animación en el centro
(`flex:1;min-width:0`) y flecha siguiente en su carril
derecho, todo dentro de la tarjeta. Fuera del recuadro,
sin tapar nada.

Verificado: bloque viejo 1→0, bloque nuevo exactamente 1,
orden DOM prev < iframe < next, 0 `position:absolute` y 0
solapes en el bloque, identidad byte a byte salvo el bloque
(deshacerlo recupera la vista previa anterior), 12 páginas
embebidas con hash conjunto intacto (`5bab2483…`), parche
regenerable byte-idéntico (`8a1870a4…`), puerta node 8/8,
sin red externa nueva. Ids, aria-labels, título, contador
1/12 y párrafo ancho intactos.

**Vista previa privada actualizada:**
https://muse.ai/files/1206987052509189/2229626477957995/fd1rs0xedgeapux53z4ts0k8/web-nueva-wsplang-preview.html
— caduca el 2027-01-02; cualquiera con el enlace puede
abrirlo, no compartir; puede descargarse en vez de
abrirse: abrirlo desde Descargas.

Límite honesto: parche sin aplicar a la web pública, que
sigue con las flechas superpuestas hasta aplicarlo sobre el
main vigente y empujar. Verificado por relectura y
geometría DOM/CSS calculada, sin captura en navegador real.
La animación se estrecha lo que ocupan los dos carriles
laterales (40–52 px por lado según pantalla).

Ficheros: PLAN.md, build_page.py, update_preview.py,
verify.js, mcp_validate.py/json, results.json,
parche/docs/index.html (instrucción exacta para el repo).

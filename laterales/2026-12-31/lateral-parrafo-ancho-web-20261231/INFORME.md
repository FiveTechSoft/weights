# Informe lateral — párrafo al ancho del encabezado (2026-12-31)

**Veredicto: POSITIVO, todo con MCP** (`validate_plan`
kind='lateral' 17/17 antes de construir, más `server_info`
y `round_status` de solo lectura; ronda 187 intacta, nada
encolado, sin push).

Fácil: el párrafo bajo el titular estaba encerrado en
36rem y el encabezado ocupaba todo el ancho. Ahora la regla
es `.lead{...width:100%;max-width:none}` y el `h1` tampoco
tiene `max-width`: ambos viven en el mismo contenedor hero,
así que comparten exactamente el mismo ancho de caja en
cualquier pantalla. El texto se reparte en menos líneas.

Verificado: regla vieja 1→0, regla nueva exactamente 1,
texto del párrafo intacto 1 vez, identidad byte a byte
salvo esa regla (deshacerla recupera la vista previa
anterior), 12 páginas embebidas con hash conjunto intacto
(`5bab2483…`), parche regenerable byte-idéntico
(`91a7694a…`), puerta node 7/7, sin red externa nueva.

**Vista previa privada actualizada:**
https://muse.ai/files/1206987052509189/1146926981504056/dgvsuyav1t3ryerwwlf84byv/web-nueva-wsplang-preview.html
— caduca el 2027-01-02; cualquiera con el enlace puede
abrirlo, no compartir; puede descargarse en vez de
abrirse: abrirlo desde Descargas.

Límite honesto: parche sin aplicar a la web pública, que
sigue con el párrafo estrecho hasta aplicarlo sobre el
main vigente y empujar. Verificado por relectura y
geometría CSS calculada, sin captura en navegador real.

Ficheros: PLAN.md, build_page.py, update_preview.py,
verify.js, mcp_validate.py/json, results.json,
parche/docs/index.html (instrucción exacta para el repo).

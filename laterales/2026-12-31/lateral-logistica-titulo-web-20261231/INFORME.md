# Título duplicado fuera en Logística 3D — POSITIVO (2026-12-31)

Antonio: «elimina "Piloto Logística 3D — el puerto que
anticipa" duplicado».

Todo con MCP real del repo (`engine/wsplang_mcp_server.py`
por stdio): `validate_plan` kind='lateral' 17/17 antes de
construir, más `server_info` y `round_status` (ronda 187,
siguiente 188, consistente). Lateral fuera de la cadena:
ronda 187 intacta, nada encolado, sin push.

## Qué cambió

Fuera solo el h1 visible duplicado dentro de la demo:
«Piloto Logística 3D — el puerto que anticipa». Queda el
título superior del recuadro/carrusel («Logística viva:
el puerto que anticipa») y justo debajo la demo. Se
conserva el `<title>` documental de la página para
pestaña y accesibilidad. Parche en
`parche/docs/libro/piloto-logistica-3d.html`.

## Verificación (puerta técnica 10/10, verify.js)

- La demo queda con 0 h1 y conserva canvas y `<title>`
  documental; título superior presente en portada/carrusel.
- Script/núcleo byte-idéntico (hash SHA-256 en
  `results.json`), mismo número de canvas (1).
- Portada fuera de `PAGES` byte-idéntica y todas las
  demás páginas embebidas byte-idénticas.
- Vista previa actualizada: 545.042 → 544.966 B,
  sha256 `205b1eb0…`, verificada por relectura.
- Parche regenerable byte-idéntico e igual a la página
  embebida.

**Vista previa privada actualizada:**
https://muse.ai/files/1206987052509189/1712573987205334/udaa7savpig8y3z28wqwtwnr/web-nueva-wsplang-preview.html
— caduca el 2027-01-02; cualquiera con el enlace puede
abrirlo, no lo compartas; puede descargarse en vez de
abrirse: ábrelo desde Descargas.

## Límite honesto

Parche sin aplicar a la web pública, que sigue con el h1
duplicado hasta aplicarlo sobre el main vigente y empujar.
Sin captura en navegador real en esta VM.

## Ficheros

- `PLAN.md` — plan y puerta declarada antes de medir.
- `mcp_validate.py` / `mcp_validate.json` — evidencia MCP.
- `build_page.py` — eliminación exacta e idempotente.
- `parche/docs/libro/piloto-logistica-3d.html` — demo sin h1.
- `update_preview.py` / `results.json` — actualización y cifras.
- `verify.js` — puerta técnica 10/10 por relectura.
- `MCP-PROPUESTA.md` — mejora propuesta desde el uso.

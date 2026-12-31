# Títulos duplicados fuera en Gaming, ajedrez realista y Sudoku 3D — PARCIAL por subida (2026-12-31)

Antonio: «elimina "Piloto Gaming 3D — el NPC que se adapta
al jugador", suficiente el titulo arriba»; después:
«idem ajedrez realista» e «idem Sudoku 3D».

Todo con MCP real del repo (`engine/wsplang_mcp_server.py`
por stdio): `validate_plan` kind='lateral' 17/17 antes de
construir, más `server_info` y `round_status` (ronda 187,
siguiente 188, consistente). Lateral fuera de la cadena:
ronda 187 intacta, nada encolado, sin push.

## Qué cambió

Fuera solo el h1 visible duplicado dentro de cada demo:

- Gaming: «Piloto Gaming 3D — el NPC que se adapta al
  jugador».
- Ajedrez realista: «Ajedrez realista jugando consigo
  mismo».
- Sudoku 3D: «Sudoku 3D paso a paso».

Queda el título superior del recuadro/carrusel y justo
debajo la demo. Se conserva el `<title>` documental de
cada página para pestaña y accesibilidad. Parche con las
tres páginas en `parche/docs/libro/piloto-gaming-3d.html`,
`parche/docs/libro/ajedrez-realista.html` y
`parche/docs/libro/sudoku-dinamico.html`.

## Verificación local (puerta técnica 12/12, verify.js)

- Las tres demos quedan con 0 h1 y conservan canvas y
  `<title>` documental; títulos superiores presentes en
  la portada/carrusel.
- Script/núcleo byte-idéntico en las tres páginas (hash
  SHA-256 en `results.json`), mismo número de canvas.
- Portada fuera de `PAGES` byte-idéntica y todas las
  demás páginas embebidas byte-idénticas.
- Vista previa local actualizada: 498.580 → 498.392 B,
  sha256 `a4d0db9c…`, verificada por relectura.
- Parche regenerable byte-idéntico e igual a las páginas
  embebidas.

## Límite honesto / por qué PARCIAL

La subida de la vista previa actualizada fue rechazada
con HTTP 429 (demasiadas peticiones) y no se publicó
nada en ese intento; por tanto no hay enlace nuevo de
esta pasada y el enlace anterior no debe darse por
actualizado con este cambio. La vista previa local sí
está actualizada y verificada en
`~/workspace/your_files/web-nueva-wsplang-preview.html`.
Parche sin aplicar a la web pública, que sigue con los
h1 duplicados hasta aplicarlo sobre el main vigente y
empujar. Sin captura en navegador real en esta VM.

## Ficheros

- `PLAN.md` — plan y puerta declarada antes de medir.
- `mcp_validate.py` / `mcp_validate.json` — evidencia MCP.
- `build_page.py` — eliminación exacta e idempotente.
- `parche/docs/libro/*.html` — las tres demos sin h1.
- `update_preview.py` / `results.json` — actualización y cifras.
- `verify.js` — puerta técnica 12/12 por relectura.
- `MCP-PROPUESTA.md` — mejora propuesta desde el uso.

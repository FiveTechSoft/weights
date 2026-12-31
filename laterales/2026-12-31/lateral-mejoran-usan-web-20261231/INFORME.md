# Lateral — titular «Mejoran cuanto más se usan» (2026-12-31)

**Veredicto: POSITIVO, todo con MCP** (`validate_plan`
kind='lateral' 17/17 antes de construir, más `server_info`
y `round_status` de solo lectura; ronda 187 intacta, nada
encolado, sin push, repo sin tocar).

## Fácil

Antonio pidió cambiar la frase antigua del titular por
«Mejoran cuanto mas se usan». La portada ya llevaba la
frase intermedia de hoy («Un modelo de IA está vivo si
cambia y mejora por su uso en tiempo real»); ahora el
titular principal dice exactamente **«Mejoran cuanto más
se usan»**, con el degradado en «más se usan».

## Verificado

- h1 nuevo exactamente 1 vez; texto visible exacto
  «Mejoran cuanto más se usan»; cero «está muerto», cero
  «están vivos» y cero h1 anterior en toda la vista previa.
- Identidad salvo el titular: revirtiendo solo ese h1 se
  recupera byte a byte el contenido anterior
  (474.954 → 474.910 B).
- 12 páginas embebidas intactas, mismo hash SHA-256 antes
  y después.
- Slogan, hero de movilidad, openPage y «WSPLang» sin
  guion presentes; parche regenerable byte-idéntico y sin
  red externa.
- Puerta node 14/14 (`verify.js`).

## Límite honesto

Parche sin aplicar a la web pública, que sigue con el
titular anterior hasta que el agente principal lo aplique
sobre el main vigente y empuje. Verificado por relectura
y conteo exacto, sin captura en navegador real en esta VM.

## Vista previa privada actualizada

https://muse.ai/files/1206987052509189/1465772642308251/ia5s139etgg2r196z2xuwnk4/web-nueva-wsplang-preview.html
— caduca el 2027-01-02; cualquiera con el enlace puede
abrirlo, no compartir; puede descargarse en vez de
abrirse: abrirlo desde Descargas.

## Ficheros

- `PLAN.md` — plan y puerta declarada antes de medir.
- `mcp_validate.py` / `mcp_validate.json` — evidencia MCP.
- `build_page.py` — genera el parche, `transform_preview()`.
- `parche/docs/index.html` — fragmento h1 exacto para el repo.
- `update_preview.py` / `results.json` — actualización y cifras.
- `verify.js` — puerta 14/14 por relectura.
- `MCP-PROPUESTA.md` — mejora propuesta desde el uso.

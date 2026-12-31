# Lateral — demos solo con título (2026-12-31)

**Veredicto: POSITIVO, todo con MCP** (`validate_plan`
kind='lateral' 17/17 antes de construir, más `server_info`
y `round_status` de solo lectura; ronda 187 intacta, nada
encolado, sin push, repo sin tocar).

## Fácil

Antonio: en gaming sobra todo el bloque de cabecera
(GitHub, Libro · Ejemplos en vivo · Pilotos, frase
«está muerto / están vivos», slogan y descripción larga);
«con el titulo superior es suficiente». Y «idem ajedrez».

Hecho en las 12 demos embebidas (movilidad, logística,
invernadero, gaming, ajedrez, Go, Rubik, Sudoku, mundo
3D, paridad, foto animada y forma geométrica): fuera
navegación, kicker/eyebrow, frase, slogan de cabecera,
descripción inicial y badges; queda solo el título
superior (h1) y justo debajo la demo en marcha. En
ajedrez queda «Ajedrez realista jugando consigo mismo» y
el tablero, sin frase ni descripción.

## Verificado

- 33 elementos de cabecera quitados en total (movilidad
  6, invernadero 5, logística/gaming/foto 3, ajedrez/Go/
  Rubik/mundo/paridad/forma 2, Sudoku 1); cero restos de
  cabecera antes de la demo en las 12 páginas.
- Cada demo conserva exactamente 1 h1 con su título; en
  gaming y ajedrez, cero «está muerto», cero slogan y
  cero el bloque citado por Antonio.
- Demo intacta: mismo número de canvas, script/núcleo
  byte-idéntico página a página (hash SHA-256 en
  `results.json`), controles y paneles sin tocar; las
  cifras selladas no cambian. Limpieza idempotente.
- Portada byte-idéntica fuera de las páginas embebidas
  (titular «Mejoran cuanto más se usan», flechas,
  openPage); vista previa 476.747 → 467.663 B, releyendo
  la vigente justo antes de escribir para no pisar el
  lateral del invernadero desde arriba.
- Parche con las 12 páginas limpias en
  `parche/docs/libro/*.html`, regenerable byte-idéntico.
- Puerta node 12/12 (`verify.js`).

## Límite honesto

Parche sin aplicar a la web pública, que sigue con las
cabeceras hasta que el agente principal lo aplique sobre
el main vigente y empuje. Verificado por relectura y
conteo exacto, sin captura en navegador real en esta VM.
Solo se quitó la cabecera: los textos honestos de límites
dentro de los paneles se quedan.

## Vista previa privada actualizada

https://muse.ai/files/1206987052509189/2407363726693079/e5rbefs71jell0ex7svhids4/web-nueva-wsplang-preview.html
— caduca el 2027-01-02; cualquiera con el enlace puede
abrirlo, no compartir; puede descargarse en vez de
abrirse: abrirlo desde Descargas.

## Ficheros

- `PLAN.md` — plan y puerta declarada antes de medir.
- `mcp_validate.py` / `mcp_validate.json` — evidencia MCP.
- `build_page.py` — limpieza idempotente y parche.
- `parche/docs/libro/*.html` — las 12 demos solo con título.
- `update_preview.py` / `results.json` — actualización y cifras.
- `verify.js` — puerta 12/12 por relectura.
- `MCP-PROPUESTA.md` — mejora propuesta desde el uso.

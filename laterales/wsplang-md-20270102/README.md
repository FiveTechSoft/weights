# Renombrar WSP-LANG.md a WSPLang.md (2027-01-02)

**POSITIVO, todo con MCP** (`validate_plan` válido antes de medir,
sin missing; ronda 187 intacta, nada encolado, sin push). Fácil:
como cambiar el letrero de la puerta del taller — la habitación es
la misma, todos los carteles vivos apuntan al nombre nuevo y las
fotos viejas del álbum conservan su pie.

## Qué cambia (sobre main remoto c011c47, ficheros traídos, no memoria)
- `WSPLang.md` nuevo: contenido idéntico a `WSP-LANG.md` salvo una
  autorreferencia viva (diff de una línea). La línea histórica
  `git show 4bd3603:WSP-LANG.md` se queda: nombra el fichero como
  era entonces.
- Referencias vivas actualizadas (22 menciones): MCP
  (`engine/wsplang_mcp_server.py`: ruta de `get_spec`, docstrings,
  aguja `nota_wsp` de `validate_plan`, texto de cierre de ronda),
  tests MCP, README, WSP-MCP-SETUP, `scripts/build_book_site.py`,
  `scripts/regenerate_check_matrix.py`, matriz de programas y
  programa canónico 00.
- Mejora MCP desde el uso: `validate_plan` acepta `wsplang.md`
  (y sigue aceptando `wsp-lang.md` en planes viejos); `get_spec`
  mantiene alias `doc='wsplang'/'wsp-lang'`, la ruta devuelta es
  `WSPLang.md`. De paso, dos aserciones de test rotas por la
  traducción a inglés (`Sintaxis`→`Syntax`, `ronda 150`→
  `round 150`) corregidas: fallaban en main, no por el renombrado.
- Intactos a propósito: registros históricos (`laterales/`,
  `roadmap.md`, entradas de `CHANGELOG.md`) y páginas generadas
  `docs/libro/` (se regeneran desde la fuente renombrada; la
  página pasará a `wsplang-md.html`).

## Verificación
- Árbol scratch solo con `WSPLang.md` (sin el nombre viejo), MCP
  real por stdio: `get_spec` ok=true, path `WSPLang.md`, 7
  secciones, igual que el índice viejo (7). Control negativo:
  servidor viejo sobre árbol renombrado → «WSP-LANG.md no
  encontrado», como debe ser.
- `validate_plan` del plan: válido, sin missing.
- Tests `TestSpec` 4/4 en scratch; ruff E9/F limpio en Python
  tocado (ruff completo sin config del repo marca deuda previa).
- Suite completa no corrida en scratch (declarado); `round_status`
  en scratch sin tests de ronda da consistente=false por árbol
  parcial, no por el renombrado.

## Staging y paso que falta
`push-wsplang-md-20270102/`: 13 ficheros, 2 trozos (1: engine+tests,
2: resto), SHA-256 verificado, sin workflows ni
`data/nanowsp_key.npz`. **Push-files no borra**: tras empujar los
2 trozos hay que borrar `WSP-LANG.md` con `delete_file`
(owner FiveTechSoft, repo weights, path WSP-LANG.md, branch main)
para completar el renombrado; hasta entonces conviven ambos.
Límite: enlaces externos a `WSP-LANG.md` se rompen (GitHub no
redirige ficheros renombrados).

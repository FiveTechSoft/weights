# WSPLang en vez de WSP-Lang (2027-01-02)

**POSITIVO en el alcance vivo, todo con MCP** (`validate_plan`
válido 16/16 antes de medir, `validate_syntax` PASS,
`round_status` consistente, siguiente 188; ronda 187 intacta, nada
encolado, sin push). Fácil: repintar todos los letreros vivos del
taller — la habitación, las herramientas y las medidas quedan
idénticas, solo cambia el nombre; las fotos viejas del álbum
(registros históricos) conservan su pie.

## Qué cambia (sobre main remoto b523db1, ficheros traídos)
- Búsqueda de código por la frase exacta: 667 ficheros únicos.
  Alcance vivo definido en el PLAN: 146 ficheros (raíz, docs
  vigentes, engine/, tests/, programs/, examples/, scripts/,
  retos/, rig/, notebooks/). De ellos **141 traían la forma vieja:
  301 menciones «WSP-Lang» → «WSPLang»**, 299 líneas cambiadas,
  0 restantes en los ficheros staged. Los otros 5 ya estaban
  limpios en el head (WSPLang.md, WSP-MCP-SETUP.md,
  tests/test_wsplang_mcp_server.py y los dos nanowsp_algebraic,
  que solo casaban por «nanowsp-language»): índice de búsqueda
  por detrás del head, declarado.
- Incluye la única referencia viva a `WSP-Lang.md`
  (programs/canonical/00_offline_smoke.wspl), que ahora apunta a
  `WSPLang.md`, y las cadenas de salida del motor (banner de
  sintaxis, descripción CLI, informe arch_diff, tabla bench) con
  su único assert de cadena (tests/test_wsplang_10.py, docstring
  «WSPLang 1.0.0») cambiado en el mismo trozo 1.
- Ficheros nuevos del Synthetic Learner y portada docs/index.html
  comprobados aparte en el mismo head: 0 menciones viejas, ya
  dicen WSPLang.
- Intactos a propósito, declarado: registros históricos
  laterales/ (407 ficheros), docs/libro/ generado, lab/, roadmap,
  CHANGELOG, predictions y specs viejas docs/wsplang_0.*. También
  quedan los alias API `doc="wsp-lang"` del MCP, la línea histórica
  `git show 4bd3603:WSP-LANG.md` y el test de escape `../../WSP-LANG`:
  son identificadores e historia, no menciones.

## Verificación
- Identidad salvo el nombre, línea a línea en los 141 ficheros:
  mismo número de líneas y cada línea cambiada igual a la original
  tras la sustitución; recuento WSPLang = 41 previos + 301 nuevos
  en los staged. Control sin-cambio: el árbol original traía las
  301 menciones.
- Sin ejecutar código traído: recuento de texto, diff por líneas,
  parse ast de los .py staged (solo parse) y parse JSON de
  .json/.ipynb. Suite completa no corrida en scratch (declarado);
  la corre CI tras el push.
- Staging `push-wsplang-nombre2-20270102/`: 149 ficheros
  (141 vivos + 8 de registro del lateral), 5 trozos de <600 KB
  (motor+test de cadena primero), SHA-256 verificado con
  `sha256sum -c`, sin workflows ni `data/nanowsp_key.npz`.

## Límite honesto
Positivo en lo vivo, no en todo el repo: si Antonio quiere también
los registros históricos y el libro generado, es otra pasada
(521 ficheros más) que reescribe historia; no se hizo sin su
palabra. Los digests sobre texto de programas .wspl con comentarios
renombrados pueden cambiar; CI lo caza tras el push.

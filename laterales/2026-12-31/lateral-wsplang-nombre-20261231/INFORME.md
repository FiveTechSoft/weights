# Nombre WSPLang sin guion — POSITIVO (2026-12-31)

Antonio: «cambia todas las menciones a WSP-Lang a WSPLang».
Todo con MCP: `validate_plan` kind='lateral' 17/17 antes de
construir, más `server_info` y `round_status` de solo lectura
(ronda 187 última, siguiente 188, consistente). Ronda 187
intacta, nada encolado, sin push, repo sin tocar en este lateral.

## Qué cambió

En la web (vista previa vigente): **35 menciones cambiadas,
0 restantes** — 9 en la portada (título, logo, lead, tabla
modelo vivo, tarjeta foto animada, pie…) y 26 en las 11
páginas embebidas (movilidad 3, logística 3, agro 3, gaming
3, paridad 4, foto animada 4, go 2, ajedrez/rubik/sudoku/
mundo 1 cada una). Ahora todo dice **WSPLang**.

Identidad salvo el nombre: revirtiendo WSPLang -> WSP-Lang se
recupera byte a byte la portada y cada página embebida
anterior. Frase, slogan, hero de movilidad y tarjetas intactos.

Para el repo: `parche/aplicar_nombre.py`, sustitución exacta
en ficheros de texto, idempotente, sin tocar binarios ni
`data/nanowsp_key.npz`. Probado en copia (2 menciones,
segunda pasada 0, binario y npz intactos, identificadores
`wsplang_mcp_server.py`/`.wspl` intactos). Inventario en el
checkout local (desincronizado, orientativo):
`parche/inventario-checkout-local.txt`, 167 ficheros y 470
menciones.

No se renombran identificadores ni rutas (`wsplang`, `.wspl`):
son API y enlaces, no menciones; cambiarlos rompería imports.

## Puerta (declarada en PLAN.md antes de medir)

1. 0 «WSP-Lang» en portada y embebidas; «WSPLang» 9+26=35,
   igual que antes había: SÍ.
2. Identidad byte a byte salvo el nombre, 11 páginas: SÍ.
3. Script en copia: sustituye, idempotente, binarios/npz e
   identificadores intactos: SÍ.
4. Frase, slogan, hero movilidad, openPage presentes: SÍ.
5. Vista previa actualizada y verificada por relectura
   (verify.js 10/10): SÍ.

Veredicto: POSITIVO.

Vista previa privada (caduca 2027-01-02; cualquiera con el
enlace puede abrirlo, no compartir; puede descargarse en vez
de abrirse: abrir desde Descargas):
https://muse.ai/files/1206987052509189/1712283937033499/e705v3x3qnht0rbrzud44x5m/web-nueva-wsplang-preview.html

## Límites honestos

La web pública y el repo siguen diciendo WSP-Lang hasta que
el agente principal aplique `parche/aplicar_nombre.py` sobre
el main vigente, corra la suite completa (algún test puede
esperar el nombre viejo en cadenas y habrá que actualizarlo)
y empuje. Verificado por relectura y conteo exacto, sin
captura en navegador real en esta VM. Siguiente pieza sin
encolar: aplicar al repo y avisar.

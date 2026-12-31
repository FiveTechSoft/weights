# «Explícamelo» en vez de «Leer el libro» — POSITIVO (2026-12-31)

Antonio: «cambia "Leer el libro" por "Explícamelo"».
Todo con MCP: `validate_plan` kind='lateral' 17/17 antes de
construir, más `server_info` y `round_status` de solo lectura
(ronda 187 última, siguiente 188, consistente). Ronda 187
intacta, nada encolado, sin push, repo sin tocar en este lateral.

## Qué cambió

En la portada de la vista previa vigente, el botón secundario
del hero ahora dice **«Explícamelo»**:

`<a class="btn ghost" href="#libro">Explícamelo</a>`

Mismo destino `#libro`, mismas clases y posición. Antes había
1 «Leer el libro» y 0 botones «Explícamelo»; después, 0 y 1.
Revirtiendo solo esa etiqueta se recupera byte a byte la
vista previa anterior (447.052 B -> 447.051 B). Las 11 páginas
embebidas quedan intactas, con el mismo hash conjunto.
Frase modelo estático/vivo, slogan, hero de movilidad,
tarjetas, `openPage` y «WSPLang» sin guion presentes.

Parche para el repo en `parche/docs/index.html`: fragmento CTA
exacto, regenerable byte-idéntico con `build_page.py`, sin red
externa nueva.

## Puerta (declarada en PLAN.md antes de medir)

1. Botón exacto 1 vez y 0 «Leer el libro» en portada: SÍ.
2. Identidad byte a byte salvo la etiqueta; 11 páginas
   embebidas con hash intacto: SÍ.
3. Frase, slogan, hero movilidad, openPage y WSPLang: SÍ.
4. Parche regenerable byte-idéntico y sin red nueva: SÍ.
5. Vista previa actualizada y verificada por relectura
   (`verify.js` 12/12): SÍ.

Veredicto: POSITIVO.

Vista previa privada (caduca 2027-01-02; cualquiera con el
enlace puede abrirlo, no compartir; puede descargarse en vez
de abrirse: abrir desde Descargas):
https://muse.ai/files/1206987052509189/1932836011468168/ih7toiaqjqly8aywgeqqcytk/web-nueva-wsplang-preview.html

## Límites honestos

La web pública sigue diciendo «Leer el libro» hasta que el
agente principal aplique el parche sobre el main vigente y
empuje. Verificado por relectura y conteo exacto, sin captura
en navegador real en esta VM.

# Frase IA viva nueva — POSITIVO (2026-12-31)

Antonio: «cambiemos "Un modelo estático de IA está muerto.
Los modelos de IA nuestros están vivos." por "Un modelo de
IA está vivo si cambia y mejora por su uso en tiempo real"».
Todo con MCP: `validate_plan` kind='lateral' 17/17 antes de
construir (tras declarar el umbral numérico ≥/≤ que pidió
el validador, sin mover la puerta), más `server_info` y
`round_status` de solo lectura (ronda 187 última, siguiente
188, consistente). Ronda 187 intacta, nada encolado, sin
push, repo sin tocar en este lateral.

## Qué cambió

El titular principal (h1) de la portada de la vista previa
vigente ahora dice, como texto visible exacto:

**«Un modelo de IA está vivo si cambia y mejora por su uso
en tiempo real»**

con el degradado conservado en «cambia y mejora por su uso
en tiempo real». Antes: 1 h1 antiguo, «está muerto» 1 y
«están vivos» 1; después: h1 nuevo 1 y ambos 0 en toda la
vista previa. Revirtiendo solo ese h1 se recupera byte a
byte la vista previa anterior (447.051 B -> 447.042 B). Las
11 páginas embebidas quedan intactas, con el mismo hash
conjunto. Slogan, botón «Explícamelo», hero de movilidad,
`openPage` y «WSPLang» sin guion presentes. La tabla
comparativa «Modelo estático de IA / Modelo vivo WSPLang»
no es la frase y queda intacta.

Parche para el repo en `parche/docs/index.html`: fragmento
h1 exacto, regenerable byte-idéntico con `build_page.py`,
sin red externa nueva.

## Puerta (declarada en PLAN.md antes de medir)

1. H1 nuevo 1 vez, texto visible exacto, 0 «está muerto» y
   0 «están vivos»: SÍ.
2. Identidad byte a byte salvo el titular; 11 páginas
   embebidas con hash intacto: SÍ.
3. Slogan, «Explícamelo», hero movilidad, openPage y
   WSPLang: SÍ.
4. Parche regenerable byte-idéntico y sin red nueva: SÍ.
5. Vista previa actualizada y verificada por relectura
   (`verify.js` 14/14): SÍ.

Veredicto: POSITIVO.

Vista previa privada (caduca 2027-01-02; cualquiera con el
enlace puede abrirlo, no compartir; puede descargarse en vez
de abrirse: abrir desde Descargas):
https://muse.ai/files/1206987052509189/1745107137040357/f7ydbuepfqq23k4h20k5chlu/web-nueva-wsplang-preview.html

## Límites honestos

La web pública sigue con la frase antigua hasta que el
agente principal aplique el parche sobre el main vigente y
empuje. Verificado por relectura y conteo exacto, sin captura
en navegador real en esta VM.

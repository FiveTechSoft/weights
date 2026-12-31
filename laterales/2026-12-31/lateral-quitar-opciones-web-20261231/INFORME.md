# Quitar opciones de arriba — POSITIVO (2026-12-31)

Antonio: «quita estas tres opciones arriba para que suba el
grafic. Probar los pilotos en vivo / Leer el libro /
Tecnología para mejorar la vida de todos». En la portada
vigente «Leer el libro» ya se llamaba «Explícamelo».
Todo con MCP: `validate_plan` kind='lateral' 17/17 antes de
construir, más `server_info` y `round_status` de solo
lectura (ronda 187 última, siguiente 188, consistente).
Ronda 187 intacta, nada encolado, sin push, repo sin tocar
en este lateral.

## Qué cambió

Fuera del hero de la portada, y solo de ahí: el bloque de
botones «Probar los pilotos en vivo» + «Explícamelo» y la
línea slogan «Tecnología para mejorar la vida de todos».
El gráfico de movilidad queda inmediatamente tras el lead,
más arriba. Antes: bloque 1, «Probar los pilotos en vivo» 1,
«Explícamelo» 1, slogan total 3; después: 0, 0, 0 y 2 (el
slogan del pie y de la meta descripción quedan: no son las
opciones de arriba). Reinsertando el bloque tras el lead se
recupera byte a byte la vista previa anterior
(470.180 B -> 469.972 B). Las 12 páginas embebidas quedan
intactas, con el mismo hash conjunto. Titular nuevo, hero de
movilidad, `openPage` y «WSPLang» sin guion presentes.

Retorno y corrección: el primer patrón exacto falló porque
el bloque lleva saltos de línea (0 coincidencias, sin
escribir nada); corregido el patrón, puerta sin mover.

Parche para el repo en `parche/docs/index.html`: instrucción
exacta de borrado, regenerable byte-idéntico con
`build_page.py`, sin red externa nueva.

## Puerta (declarada en PLAN.md antes de medir)

1. Bloque fuera: «Probar los pilotos en vivo» 0,
   «Explícamelo» 0, slogan del hero 0 y slogan total baja
   exactamente en 1 (3 -> 2): SÍ.
2. Identidad salvo el bloque; 12 páginas embebidas con hash
   intacto: SÍ.
3. Resto intacto y gráfico inmediatamente tras el lead: SÍ.
4. Parche regenerable byte-idéntico y sin red nueva: SÍ.
5. Vista previa actualizada y verificada por relectura
   (`verify.js` 14/14): SÍ.

Veredicto: POSITIVO.

Vista previa privada (caduca 2027-01-02; cualquiera con el
enlace puede abrirlo, no compartir; puede descargarse en vez
de abrirse: abrir desde Descargas):
https://muse.ai/files/1206987052509189/1543146074342091/2st3o01rjgmydi74xduvmvrv/web-nueva-wsplang-preview.html

## Límites honestos

La web pública sigue con las tres opciones hasta que el
agente principal aplique el parche sobre el main vigente y
empuje. Verificado por relectura y conteo exacto, sin captura
en navegador real en esta VM.

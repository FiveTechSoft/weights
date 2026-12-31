# Portada con movilidad en vez de pesos vivos — POSITIVO (2026-12-31)

Antonio, con captura del bloque «PESOS VIVOS,
REESCRIBIÉNDOSE AHORA»: «en vez de esto, muestra ahi el
ejemplo de movilidad». Todo con MCP: `validate_plan`
kind='lateral' 17/17 antes de construir, más `server_info`
y `round_status` de solo lectura (ronda 187 última,
siguiente 188, consistente). Ronda 187 intacta, nada
encolado, sin push, repo sin tocar en este lateral.

## Qué cambió

En el hero de la portada, el hueco de la derecha ya no es
la red rosa de pesos ni las barras peso 1..6: es el ejemplo
de movilidad en vivo, en marcha al abrir sin clic.

- Título: «Movilidad viva, aprendiendo ahora», marcador
  `portada:movilidad-en-vez-de-pesos`.
- Iframe de 420px que al cargar se rellena con la página
  Piloto Movilidad ya embebida (red de 7 calles WebGL,
  ángulo aéreo diagonal por defecto, avenida principal
  enfocada, congestión predicha, «Demo en marcha»), sin
  duplicar sus 61.563 B.
- Debajo: «R² sellado 0,986 · 14 bytes» y botón «Abrir a
  pantalla completa →» al visor de siempre. La tarjeta de
  movilidad sigue abajo; frase, slogan, KPIs y 11 tarjetas
  intactos.
- Parche para el repo en `parche/docs/index.html` (bloque
  hero con iframe a `libro/piloto-movilidad-3d.html`),
  generado por `build_page.py`; `update_preview.py` aplica
  lo mismo a la vista previa releyéndola antes de escribir.

La demo es exactamente la misma página ya medida
(sha256 a47f616b…, idéntica por relectura antes/después):
núcleo y cifras selladas intactos.

## Puerta (declarada en PLAN.md antes de medir)

1. Sin «Pesos vivos…», sin canvas #live ni wbars; sí título
   nuevo y marcador: SÍ.
2. Iframe hero 420px ≥ 360, srcdoc al cargar sin clic: SÍ.
3. Movilidad embebida idéntica (61.563 B, sha a47f616b…),
   ángulo aéreo diagonal; métrica R² 0,986 · 14 bytes: SÍ.
4. Frase, slogan, openPage y 11 tarjetas presentes: SÍ.
5. Sin http en el hero (811 B), regeneración del parche
   byte-idéntica (sha 26f4a6f8…), iframe repo a libro/: SÍ.
6. Runtime simulado en node: el script extraído rellena el
   iframe con la página exacta (61.563 B): SÍ.
7. Vista previa actualizada y verificada por relectura: SÍ.

Veredicto: POSITIVO (puerta completa en verify.js).

Vista previa privada (caduca 2027-01-02; cualquiera con el
enlace puede abrirlo, no compartir; puede descargarse en vez
de abrirse: abrir desde Descargas):
https://muse.ai/files/1206987052509189/1011097215120791/xvbwn6571bb0f25usmdkxbn3/web-nueva-wsplang-preview.html

## Límites honestos

Datos simulados declarados en la propia demo; WebGL propio
sin texturas fotográficas; verificado por relectura y
runtime simulado en node, sin captura en navegador real en
esta VM. Parche sin aplicar en este lateral (sin push): la
web pública sigue con pesos vivos hasta que el agente
principal aplique el bloque a docs/index.html. Siguiente
pieza sin encolar: aplicar al repo y avisar.

# Rubik proporciones — POSITIVO, todo con MCP

Antonio el 2026-12-31: «el cubo de rubik no esta bien
proporcionado, revisalo». Tenía razón.

**Veredicto: POSITIVO según la puerta declarada en PLAN.md**
(`validate_plan` 17/17 antes de construir, más `server_info`
y `round_status` de solo lectura; ronda 187 intacta, nada
encolado, sin push).

## Fácil

El cubo en 3D estaba bien construido, pero en el carrusel de
la portada se veía estirado: la portada obliga a todas las
demos a un marco panorámico 16/8,6 y el lienzo del Rubik era
640x520, casi cuadrado, así que el navegador lo estiraba un
51 % a lo ancho. Ahora el lienzo es 960x516, exactamente el
ratio del marco: distorsión 1,00, el cubo se ve cúbico.
Además se ve más grande (87 % del alto) y las pegatinas
ocupan el 89 % de cada casilla, como un Rubik de verdad
(antes 82 %, con marco negro grueso).

## Medido (node, geometría calculada + sellado repetido)

| Clausura | Resultado |
|---|---|
| Estirado en carrusel | **1,51 -> 1,00** (ratio 960/516 = 16/8,6 exacto) |
| Encuadre | caja inicial 417x450 px (87,2 % del alto); peor ángulo margen 9,8 px, nunca se sale |
| Pegatina | 89,1 % del paso, hueco 0,07, margen exterior 0,03 |
| Cara frontal | pegatina proyectada ancho/alto = 1,0000 |
| Sellado repetido | **20/20** resueltas exactas; error distancia 1,52 frente a revuelto 1,81, constante 1,71, cero 5,50 |
| Núcleo | byte-idéntico en la página (hash f6953f18…), solo constantes de dibujo |
| Vista previa | solo cambia rubik-3d; otras 11 páginas intactas, portada byte-idéntica fuera de PAGES, regeneración byte-idéntica |

## Límite honesto

Parche sin aplicar a la web pública, que sigue con el cubo
estirado hasta que el agente principal lo aplique sobre el
main vigente y empuje. Verificado por geometría calculada y
node, sin captura en navegador real en esta VM. La
resolución exacta sigue siendo búsqueda declarada; lo
aprendido en los pesos es la distancia a resuelto.

## Vista previa privada actualizada

https://muse.ai/files/1206987052509189/1215234570941963/tbgag32x6tpwqrzfbtefkhl2/web-nueva-wsplang-preview.html
— caduca el 2027-01-02; cualquiera con el enlace puede
abrirlo, no compartir; puede descargarse en vez de abrirse:
abrirlo desde Descargas.

## Ficheros

- `parche/docs/libro/rubik-3d.html`, `parche/README.md`
- `build_page.py`, `verify.js`, `update_preview.py`,
  `results.json`, `preview_checks.json`
- `PLAN.md`, `mcp_validate.py`, `mcp_validate.json`,
  `MCP-PROPUESTA.md`

# Informe lateral — cábala: letras, líneas por palabra y ratón (2026-12-31)

Antonio: «las letras hebreas que hay alrededor del circulo no
las has puesto ponlas. Al seleccionar una nueva palabra, debes
representar sus lineas en el circulo. Revisa el video por si
el circulo puede usarse con el raton».

**Veredicto: POSITIVO, todo con MCP** (`validate_plan` 17/17
antes de construir, más `server_info` y `round_status` de solo
lectura; ronda 187 intacta, nada encolado a la cadena, sin push).

## Diagnóstico

Las 22 letras se pintaban fuera del disco, sin fondo y a 25 px
sobre crema: se perdían. Y al cambiar de palabra el redibujo
dependía del bucle requestAnimationFrame; si el navegador lo
pausa (iframe/pestaña sin foco) quedaban las cuerdas anteriores.

## Corrección (retorno y corrección, puerta sin mover)

- Las 22 letras alrededor como en el vídeo: cada una en su
  disco de 20 px —negro con letra blanca y borde rojo si es de
  la palabra, crema con borde y letra del color de su clase si
  no—, fuente 28 px con familia hebrea de respaldo, esfera
  algo menor (R 208) para que todo el anillo quepa sin recorte.
- Palabra nueva = líneas al instante: `setWord` redibuja
  inmediatamente sin esperar al bucle (preset, entrada ES/EN/
  hebreo y clic en letras); respaldo por intervalo siempre.
- Ratón (y táctil) sobre el círculo: arrastrar lo gira, clic
  en una letra la añade a la palabra y dibuja sus líneas,
  pasar por encima resalta la letra en dorado con sus
  conexiones a las letras de la palabra, rueda gira. Ayuda
  visible ES/EN bajo el círculo.
- Vídeo revisado: en el reel verificado se teclean palabras,
  se resaltan letras y se señala con el dedo; no consta uso
  del ratón sobre el círculo. El ratón es añadido nuestro
  declarado, no fingido del original.
- Núcleo, idiomas ES/EN, diccionario y guematría intactos.

## Verificación (node, stub que graba textos, trazos y ratón)

Puerta **53/53**:

- Anillo: 22 letras hebreas exactas, una vez cada una, 22
  discos de fondo, dentro del lienzo con margen, fuente 28 px.
- Palabra nueva sin avanzar el bucle: אור → 2 segmentos
  blancos + halo + nodos 1,2,3; שלום → 3 segmentos + nodos
  1..4, en el frame inmediato.
- Ratón simulado: hover sobre álef marca la letra y dibuja 4
  conexiones doradas; arrastrar gira 0,60 rad; clic en bet la
  añade (שלומ → שלומב) y redibuja sus líneas.
- Red 231 + radios 22 visibles en todo frame, חמה = 53,
  231 puertas, clases 3/7/12, diccionario ES 81 / EN 82,
  12 casos fijos, 180 frames sin errores, página sin red.
- Sellado de no-regresión idéntico: 107/211 = 50,7 % frente
  a revuelto 106/211 = 50,2 %, bajo la puerta de aprendizaje
  como antes; no se reclama.

## Entrega

- Vista previa privada actualizada solo en cabala-tora (14
  páginas, demás hash intacto, 550.194 B).
- Enlace SOLO de la página cábala (36.158 B), como pidió
  Antonio: no la web de weights. Caduca el 2027-01-02;
  cualquiera con el enlace puede abrirlo, no compartir;
  puede descargarse en vez de abrirse: abrirlo desde Descargas.
  https://muse.ai/files/1206987052509189/2640499553112327/oefqcxk49h9gsas1e2w24jl4/cabala-tora.html

## Límites honestos

Sin captura en navegador real en esta VM: la verificación
graba textos, trazos y eventos simulados; el contraste final
lo juzga Antonio en su pantalla. Parche sin aplicar a la web
pública. Ninguna afirmación cabalística.

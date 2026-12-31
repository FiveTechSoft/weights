# Flechas ejemplos portada — POSITIVO (2026-12-31)

Antonio: «una flecha a cada lado del ejemplo de movilidad
para pasar al siguiente o previo ejemplo». Todo con MCP:
`validate_plan` kind='lateral' 17/17 antes de construir
(tras añadir el umbral numérico explícito que pidió el
validador), más `server_info` y `round_status` de solo
lectura (ronda 187 última, siguiente 188, consistente).
Ronda 187 intacta, nada encolado, sin push, repo sin tocar
en este lateral.

## Qué cambió

El recuadro grande de la portada ya es un carrusel: flecha
circular ‹ a la izquierda y › a la derecha del ejemplo, a
media altura sobre la animación. Por defecto sigue movilidad
viva en marcha al abrir (contador «1 / 12»); al pulsar se
pasa en círculo por los 12 ejemplos embebidos ya medidos:
movilidad, logística, agro, gaming, ajedrez, Go 64×64,
Rubik 3x3, Sudoku, mundo 3D, paridad, foto animada y forma
geométrica. Con cada ejemplo cambian la animación en marcha,
el título, la descripción con su cifra sellada, el contador
n/12 y el botón «Abrir a pantalla completa» de ese ejemplo.
Teclas ←/→ también pasan. La limpieza «solo animación» se
generalizó: oculta todo lo que no contiene el lienzo de cada
página, conservando su HUD.

Verificado: deshaciendo el bloque nuevo se recupera byte a
byte la vista previa anterior (469.972 B -> 474.984 B); las
12 páginas embebidas quedan intactas, con el mismo hash
conjunto. En node con DOM simulado (`verify.js` 7/7):
anterior desde movilidad va a forma geométrica (12/12),
siguiente vuelve a movilidad, 30 pulsaciones recorren en
orden con título/contador/descripción correctos y 0 errores,
pantalla completa abre el ejemplo mostrado y las teclas
funcionan. Parche para el repo en `parche/docs/index.html`:
instrucción exacta, regenerable byte-idéntico con
`build_page.py`, sin red externa nueva.

## Puerta (declarada en PLAN.md antes de medir)

1. Flechas ≥ 1 anterior y ≥ 1 siguiente (exactamente 1 de
   cada), a cada lado del iframe, contador «1 / 12» y
   movilidad por defecto: SÍ.
2. Carrusel circular correcto en node, 30 pulsaciones sin
   errores, título/descripción/pantalla completa por
   ejemplo: SÍ.
3. Identidad salvo el recuadro; 12 páginas embebidas con
   hash intacto: SÍ.
4. Parche regenerable byte-idéntico y sin red nueva: SÍ.
5. Vista previa actualizada y verificada por relectura: SÍ.

Veredicto: POSITIVO.

Vista previa privada (caduca 2027-01-02; cualquiera con el
enlace puede abrirlo, no compartir; puede descargarse en vez
de abrirse: abrir desde Descargas):
https://muse.ai/files/1206987052509189/1206566128508430/f7jx4dt3hbt3eh37cnzzwrw5/web-nueva-wsplang-preview.html

## Límites honestos

La web pública sigue sin flechas hasta que el agente
principal aplique el parche sobre el main vigente y empuje.
Verificado por relectura y node con DOM simulado, sin
captura en navegador real en esta VM. En ejemplos con
varios lienzos (foto animada, paridad) el recuadro muestra
el panel principal; la página completa sigue a un clic en
«Abrir a pantalla completa».

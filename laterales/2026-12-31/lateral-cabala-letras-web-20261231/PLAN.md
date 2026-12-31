# Plan lateral — cábala: letras alrededor, líneas por palabra y ratón (2026-12-31)

Antonio: «las letras hebreas que hay alrededor del circulo no
las has puesto ponlas. Al seleccionar una nueva palabra, debes
representar sus lineas en el circulo. Revisa el video por si
el circulo puede usarse con el raton».

Diagnóstico: las 22 letras se pintaban fuera del disco, sin
fondo y a 25 px sobre crema, fáciles de perder en la vista
embebida; y al cambiar de palabra el redibujo dependía del
bucle requestAnimationFrame, que si el navegador lo pausa
(pestaña/iframe sin foco) deja las cuerdas de la palabra
anterior. En el vídeo verificado (reel de gonbenari, Séfer
Yetzirá) se ve teclear palabras, resaltar letras y señalar
con el dedo; no consta uso del ratón sobre el círculo. Aun
así se añade ratón útil y declarado, sin fingir que sale
del vídeo.

## Objetivo

1. Las 22 letras hebreas alrededor del círculo bien visibles
   como en el vídeo: cada una en su disco (negro con letra
   blanca si es de la palabra, crema con borde y letra de su
   clase si no), fuente grande con familia hebrea de
   respaldo, todo dentro del lienzo sin recorte.
2. Al seleccionar una nueva palabra (preset, entrada ES/EN/
   hebreo o clic en letras) sus líneas se representan al
   instante: redibujo inmediato en setWord sin esperar al
   bucle, cuerdas blancas completas con halo rojo y nodos
   numerados de la palabra nueva.
3. Ratón sobre el círculo: arrastrar gira el círculo;
   clic en una letra la añade a la palabra (y sus líneas se
   dibujan); pasar por encima resalta la letra y sus
   conexiones con las letras de la palabra. Táctil igual
   con pointer events. Ayuda visible ES/EN.
4. Núcleo, idiomas ES/EN, guematría y sellado intactos.

## Puerta (declarada antes de medir)

1. Frame grabado con stub: 22 letras hebreas pintadas con
   fillText (las 22 exactas, una vez cada una como letra del
   anillo), 22 discos de fondo, posiciones dentro del lienzo
   (margen >= 4 px), fuente >= 26 px.
2. Cambio de palabra: tras setWord('אור') sin avanzar el
   bucle, el último frame ya trae las cuerdas de אור
   (2 segmentos blancos grosor >= 3 con halo rojo) y nodos
   1..3; tras setWord('שלום') trae 3 segmentos. Umbral
   numérico: segmentos = letras-1 exactos en 2/2 cambios.
3. Ratón simulado en node: arrastrar 120 px cambia rot en
   >= 0,3 rad; clic sobre la letra álef la añade a la
   palabra y redibuja; hover sobre una letra marca hover y
   dibuja sus conexiones (>= 1 línea extra resaltada).
4. חמה por defecto, guematría 53, 22 letras, 231 puertas,
   clases 3/7/12, ES/EN y diccionario intactos (12 casos
   fijos), sellado de no-regresión idéntico (50,7 % frente
   a 50,2 % revuelto, bajo la puerta de aprendizaje como
   antes, sin reclamarla), 180 frames sin errores, página
   sin red, un h1.
5. Vista previa actualizada solo en cabala-tora, demás
   páginas hash intacto; enlace entregado SOLO de la página
   cábala o límite de subida declarado.

Umbral numérico: letras anillo = 22/22, segmentos palabra
nueva exactos 2/2, rot tras arrastre >= 0,3 rad, guematría
= 53, sellado idéntico 107/211 frente a 106/211.

## Límites honestos previstos

Sin captura en navegador real en esta VM: verificación por
node con stub que graba textos, trazos y eventos de ratón
simulados. Del vídeo no consta ratón sobre el círculo: el
ratón es añadido nuestro declarado. Parche sin aplicar a
la web pública. Reproducción de lo visible en el vídeo/
capturas, sin inventar funciones del original.

## Declaraciones MCP

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada encolado a la cadena; la cadena
elige, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json, reanudacion desde results.json y la pagina
generada. Presupuesto CPU segundos: 600 maximo.
Parada declarada: no se ajustan semillas ni umbrales tras
ver resultados; si no cruza, parada y veredicto honesto.
Riesgos declarados antes de medir: la vista previa puede
cambiar por laterales en paralelo; la subida del enlace
puede devolver 429; sin navegador real el contraste final lo
juzga Antonio en su pantalla.
Metrica secundaria: guematria exacta de la palabra por
defecto, umbral declarado = 53.
Brazos de comparacion declarados a igual coste: aprendiz,
control_revuelto (pesos permutados), constante (paso cero)
y base (pesos cero) para el nucleo de prediccion, repetidos
como no-regresion sin cambiar su veredicto anterior.
Presupuesto de bytes a igual coste: pesos contados en
float32, mismos bytes en todos los brazos.
Controles declarados: revuelta, apagada (constante cero) y
sin memoria (base estatica). Medida en retenido_ood sellado:
palabras nunca vividas, fuera de distribucion de la vida del
aprendiz. Veredicto POSITIVO solo si cruza toda la puerta;
si no, PARCIAL o NEGATIVO honesto.

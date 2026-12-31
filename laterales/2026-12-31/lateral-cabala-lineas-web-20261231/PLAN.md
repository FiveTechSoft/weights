# Plan lateral — cábala: líneas y conexiones visibles en la esfera (2026-12-31)

Antonio: «en la esfera (o circulo) no aparece nada (en el video
si), haz que se vean las lineas y conexiones como en el video».

Diagnóstico: las 231 cuerdas se pintaban con alfa 0,10 (casi
invisibles) y las cuerdas de la palabra se dibujaban solo en un
ciclo animado que las borraba. En el vídeo se ve la red completa
de líneas dentro del círculo negro con anillos rojos y las
cuerdas de la palabra en blanco bien marcadas.

## Objetivo

1. Red completa visible siempre: las 231 puertas (todas las
   cuerdas entre las 22 letras) con alfa y grosor bien visibles
   sobre el disco negro, como la telaraña del vídeo.
2. Anillos concéntricos y anillo rojo grueso visibles; radios
   desde el centro a cada letra tenues pero visibles.
3. Cuerdas de la palabra persistentes: polilínea completa en
   blanco grueso con halo rojo siempre dibujada (la animación
   solo mueve el punto de luz encima, nunca borra las cuerdas),
   nodos numerados en cada letra de la palabra.
4. Dibujo inmediato al abrir (primer frame sin esperar a
   requestAnimationFrame) y redibujo de respaldo por intervalo,
   para que la esfera nunca aparezca vacía.
5. Núcleo, idiomas ES/EN, guematría y sellado intactos.

## Puerta (declarada antes de medir)

1. En un frame grabado con stub que cuenta trazos: >= 231
   cuerdas de la red trazadas con alfa >= 0,30 y grosor >= 1,
   >= 22 radios, >= 9 anillos (incluido rojo grueso), cuerdas
   de la palabra >= 2 trazadas completas en blanco grosor >= 3
   en TODOS los frames muestreados (inicio, mitad y fin del
   ciclo), nodos de la palabra presentes.
2. חמה por defecto, guematría 53, 22 letras, 231 puertas,
   clases 3/7/12, ES/EN y diccionario intactos (12 casos fijos),
   sellado de no-regresión idéntico (50,7 % frente a 50,2 %
   revuelto, bajo la puerta de aprendizaje como antes, sin
   reclamarla), 180 frames sin errores, página sin red, un h1.
3. Vista previa actualizada solo en cabala-tora, demás páginas
   hash intacto; enlace entregado SOLO de la página cábala
   (Antonio pidió la web de cábala, no la de weights) o límite
   de subida declarado.

Umbral numérico: cuerdas red >= 231 con alfa >= 0,30, cuerdas
palabra completas en 3/3 fases del ciclo, guematría = 53,
sellado idéntico 107/211 frente a 106/211.

## Límites honestos previstos

Sin captura en navegador real en esta VM: verificación por node
con stub que graba trazos, alfa y grosores realmente pedidos al
canvas. Parche sin aplicar a la web pública. Reproducción de lo
visible en el vídeo/capturas, sin inventar funciones.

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

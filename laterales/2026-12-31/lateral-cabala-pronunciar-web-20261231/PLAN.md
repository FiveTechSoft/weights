# Plan lateral — cábala: botón para pronunciar la palabra (2026-12-31)

Antonio: «puedes poner un boton para que pronuncie la palabra ?».

## Objetivo

1. Botón visible junto a la palabra hebrea: «🔊 Pronunciar»
   en español y «🔊 Pronounce» en inglés, siguiendo el
   selector ES/EN existente.
2. Al pulsarlo, el navegador pronuncia la palabra hebrea
   actual con la voz del sistema (Web Speech API,
   speechSynthesis), idioma he-IL, ritmo lento (<= 0,85)
   para que se entienda, eligiendo una voz hebrea si el
   sistema la ofrece.
3. Forma vocalizada (con niqqud) para las palabras conocidas
   (presets y diccionario) para que la voz acierte las
   vocales: חמה se pronuncia como חַמָּה, שלום como שָׁלוֹם.
   Palabra desconocida: se pronuncia tal cual está escrita,
   sin inventar vocales.
4. Si el navegador no soporta voz o no hay voz hebrea, se
   dice en pantalla en ES/EN, sin fingir que sonó.
5. Núcleo, letras alrededor, líneas, ratón, idiomas ES/EN,
   guematría y sellado intactos. Sin red: la voz es la del
   propio navegador, no se descarga nada.

## Puerta (declarada antes de medir)

1. Botón en la página (id pronounce), etiqueta ES
   «Pronunciar» y EN «Pronounce» al cambiar de idioma.
2. Clic simulado en node con speechSynthesis falso: se crea
   1 utterance con texto vocalizado de la palabra actual
   (חמה -> חַמָּה), lang he-IL, rate <= 0,85, cancel previo
   llamado y speak llamado 1 vez.
3. Tras cambiar de palabra a שלום, el clic pronuncia
   שָׁלוֹם (la palabra nueva, no la anterior).
4. Sin speechSynthesis, el clic muestra aviso ES/EN de no
   soportado y no lanza error.
5. חמה por defecto, guematría 53, 22 letras, 231 puertas,
   clases 3/7/12, ES/EN y diccionario intactos (12 casos
   fijos), sellado de no-regresión idéntico (50,7 % frente
   a 50,2 % revuelto, bajo la puerta de aprendizaje como
   antes, sin reclamarla), 180 frames sin errores, página
   sin red, un h1, letras/líneas/ratón de la pasada
   anterior intactos.
6. Vista previa actualizada solo en cabala-tora, demás
   páginas hash intacto; enlace entregado SOLO de la página
   cábala o límite de subida declarado.

Umbral numérico: utterance lang = he-IL, rate <= 0,85,
speak = 1 por clic, guematría = 53, sellado idéntico
107/211 frente a 106/211.

## Límites honestos previstos

Sin navegador real ni altavoz en esta VM: verificación por
node con speechSynthesis falso que graba la utterance. La
calidad y existencia de voz hebrea depende del navegador/
sistema de Antonio; si no hay voz hebrea puede sonar con
otra voz o no sonar, y la página lo declara. Hebreo sin
vocalizar es ambiguo: solo las palabras conocidas llevan
niqqud. Parche sin aplicar a la web pública.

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
pueda devolver 429; sin navegador real la voz final la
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

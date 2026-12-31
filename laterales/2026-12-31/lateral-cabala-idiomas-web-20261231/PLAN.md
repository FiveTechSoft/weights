# Plan lateral — cábala con soporte inglés y español (2026-12-31)

Antonio, tras reproducir la herramienta cabalística de la
Torá: «Añade soporte para ingles y español».

## Objetivo

Añadir a la demo cabala-tora de la vista previa soporte
completo en inglés y español, sin perder el hebreo:

1. Interfaz bilingüe ES/EN con selector visible: título,
   botones, panel (guematría, desglose, geometría, raíz,
   conexiones, pesos vivos), clases del Séfer Yetzirá,
   nombres de letras y nota honesta cambian de idioma al
   instante, sin recargar. Español por defecto.
2. Entrada en español e inglés: escribir una palabra en
   español o inglés la lleva a su forma hebrea cuando está
   en el diccionario incorporado (vocabulario de la Torá y
   palabras comunes de la demo: luz/light = אור, paz/peace =
   שלום, sol/sun = חמה, vida/life = חיים, amor/love = אהבה,
   torá/torah = תורה, etc.), y si no está, se translitera
   letra a letra con reglas declaradas (sh→ש, ch→ח en inglés
   y ch→צ' no: ch español→ח declarado, kh→ח, ts→צ, tz→צ,
   j→י en inglés y j→ח en español declarado, ñ→נ, vocales
   a e i o u → א ה י ו ו con reglas fijas). La página
   muestra siempre qué hebreo resultó y si vino de
   diccionario o de transliteración: nunca finge traducción.
3. Presets con etiqueta en el idioma elegido junto al
   hebreo (luz/light, paz/peace...).
4. Núcleo intacto: guematría, geometría, 231 puertas,
   clases 3/7/12 y pesos vivos idénticos; el sellado
   anterior (50,7 % frente a 50,2 % revuelto, bajo la
   puerta de aprendizaje) no se maquilla ni se re-mide como
   positivo: se repite igual como control de no-regresión.

## Método

- Todo con MCP: validate_plan kind='lateral' sobre este plan
  antes de construir, más server_info y round_status de solo
  lectura. Mejora MCP propuesta si el uso revela fricción.
- Lateral fuera de la cadena: ronda 187 intacta, nada
  encolado, sin push, repo sin tocar. Parche en
  parche/docs/libro/cabala-tora.html construido desde la
  página vigente del lateral cabala-tora; vista previa
  privada actualizada releyendo la vigente justo antes de
  escribir y sustituyendo solo la página cabala-tora
  embebida, hash de las demás páginas intacto.
- Retorno y corrección si la puerta falla: un cambio cada
  vez, puerta sin mover, veredicto honesto.
- Sin red en la página: diccionario y reglas incorporados,
  sin API de traducción de terceros.

## Puerta (declarada antes de medir)

1. Selector ES/EN presente; al cambiar, título, botones,
   panel y nota quedan en el idioma elegido (verificado en
   node con stubs: textos clave en ambos idiomas, 0 textos
   clave del otro idioma en el panel tras el cambio).
2. Diccionario: al menos 40 pares ES y 40 pares EN mapean a
   hebreo exacto declarado; casos fijos: luz=אור (207),
   light=אור, paz=שלום (376), peace=שלום, sol=חמה (53),
   sun=חמה, vida=חיים, life=חיים, amor=אהבה, love=אהבה,
   torá=תורה (611), torah=תורה. Sin distinción de
   mayúsculas ni acentos en la búsqueda.
3. Transliteración determinista para palabras fuera del
   diccionario: misma entrada, mismo hebreo; reglas de
   dígrafos (sh, ch, kh, ts, tz) antes que letras sueltas;
   salida solo con letras de las 22; la página declara
   «transliterado, no traducido» / "transliterated, not
   translated" en ese caso.
4. Hebreo directo sigue funcionando igual: חמה por defecto,
   guematría 53, 22 letras, 231 puertas, clases 3/7/12,
   frames sin errores en node, página sin red, solo título
   superior.
5. No-regresión del núcleo: sellado repetido idéntico al
   anterior (aprendiz 50,7 %, revuelto 50,2 %, 211 casos),
   declarado bajo la puerta de aprendizaje como antes.
6. Vista previa actualizada: solo cambia cabala-tora, hash
   de las demás páginas intacto, enlace nuevo entregado o
   límite de subida declarado.

Umbral numérico de la puerta: diccionario ≥ 40 pares ES y
≥ 40 pares EN exactos, 12 casos fijos exactos de 12,
guematría חמה = 53, 231 puertas, sellado de no-regresión
idéntico (50,7 % frente a 50,2 % revuelto, diferencia
≥ 0,5 puntos como antes, sin reclamar la puerta de
aprendizaje de ≥ 10 puntos que ya quedó bajo).

## Límites honestos previstos

No es traducción automática general: diccionario pequeño
incorporado más transliteración por reglas declaradas; una
palabra española o inglesa fuera del diccionario se
translitera, no se traduce, y la página lo dice. Sin
captura en navegador real en esta VM: verificación por
node con stubs. La web pública no tendrá el soporte hasta
aplicar el parche sobre el main vigente. Ninguna
afirmación cabalística: geometría, guematría y estadística
de letras.

## Declaraciones MCP

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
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
puede devolver 429; la transliteración es ambigua entre
idiomas (j, ch) y se declara por idioma elegido.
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

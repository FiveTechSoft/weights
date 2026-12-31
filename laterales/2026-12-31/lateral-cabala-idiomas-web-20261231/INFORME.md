# Informe lateral — cábala con soporte inglés y español (2026-12-31)

Veredicto: **POSITIVO** en la puerta declarada, todo con MCP
(`validate_plan` 17/17 antes de construir, `server_info`,
`round_status` consistente, siguiente ronda 188; ronda 187
intacta, nada encolado, sin push). Subida de la vista previa
pendiente de aprobación: la tarjeta caducó sin respuesta y
no se reintentó; la vista previa local sí está actualizada.

Antonio: «Añade soporte para ingles y español».

## Lo añadido (verificado 37/37 en node, 180 frames)

- Selector **Español / English** en el panel: título,
  botones, panel completo (guematría/gematria, geometría,
  raíz, conexiones, pesos vivos/living weights), clases del
  Séfer Yetzirá (madres/mothers, dobles/doubles,
  simples/simples), nombres de letras (álef/aleph,
  guímel/gimel, jet/het...), presets con etiqueta
  (חמה · sol/sun) y nota honesta cambian al instante.
  Español por defecto; `lang` y título del documento siguen.
- Entrada en español e inglés además de hebreo:
  diccionario incorporado de **81 palabras ES y 82 EN**
  (luz/light=אור 207, paz/peace=שלום 376, sol/sun=חמה 53,
  vida/life, amor/love, torá/torah=תורה 611, corazón/heart,
  alma/soul, agua/water, fuego/fire...), sin distinción de
  mayúsculas ni acentos, y cruzado: «light» funciona en modo
  español y «luz» en modo inglés. Frases con todas las
  palabras en el diccionario también resuelven.
- Fuera del diccionario: transliteración determinista por
  reglas declaradas (sh→ש, ch→ח, kh→ח, ts/tz→צ, ph→פ, th→ת,
  j español→ח e inglés→י, ñ→נ, vocales a→א e→ה i→י o→ו
  u→ו), salida solo con las 22 letras.
- La página dice siempre el origen: «desde «luz» (ES) · del
  diccionario» / "from «light» (EN) · from the dictionary",
  «transliterado, no traducido» / "transliterated, not
  translated", o «hebreo directo» / "direct Hebrew".
- Núcleo intacto byte a byte (`core.js` mismo SHA-256 que
  el lateral anterior): 22 letras, 231 puertas, clases
  3/7/12, חמה=53, pesos vivos igual. No-regresión sellada
  idéntica: aprendiz 50,7 % (107/211) frente a revuelto
  50,2 % — sigue bajo la puerta de aprendizaje anterior y
  no se reclama como positivo.
- Vista previa local actualizada dos veces (idempotente):
  solo cambia la página cabala-tora embebida, hash de las
  otras 13 páginas intacto, 14 páginas, 545.042 bytes.
  Página parche de 32.238 bytes, sin red, un solo título.

## Límites honestos

No es traducción automática general: diccionario pequeño
incorporado más transliteración declarada; lo que no está
en el diccionario se translitera y la página lo dice. Sin
captura en navegador real: verificación por node con stubs
(cambio de idioma, entradas ES/EN/hebreo y frames). Parche
sin aplicar a la web pública. Ninguna afirmación
cabalística: geometría, guematría y estadística de letras.

Vista previa privada: local actualizada en
`~/workspace/your_files/web-nueva-wsplang-preview.html`;
enlace nuevo pendiente de aprobación de subida (la tarjeta
caducó; no reintentado). El enlace anterior no incluye
este soporte de idiomas.

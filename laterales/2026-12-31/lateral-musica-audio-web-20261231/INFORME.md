# Audio de la demo de música — arreglo web (2026-12-31)

**POSITIVO, todo con MCP** (`validate_plan` 17/17 antes de
construir, más `server_info` y `round_status` de solo
lectura; ronda 187 intacta, nada encolado, sin push).

Fácil: tenías razón, podía parecer muda. Antes el botón
creaba el audio pero no esperaba a que el navegador lo
activara, no tocaba ninguna nota inmediata y el volumen era
bajo. Ahora «Escuchar» es grande y rosa; al pulsarlo —o al
tocar la demo— espera a que AudioContext esté `running`,
suena una confirmación inmediata de 4 notas y sigue la
melodía con más volumen (pico 0,57 frente a ~0,21 antes),
dos osciladores por nota, ganancia maestra y compresor.
El botón dice «🔊 Sonando · Pausar» y pausa de verdad; si
el navegador bloquea el audio, lo dice en vez de fingir.

## Verificado

- Puerta 22/22 en node con WebAudio simulado: contexto
  `running`, 4 notas de confirmación, 8 osciladores,
  melodía continúa (26 notas tras 40 frames más), toque en
  canvas activa, pausa suspende.
- Núcleo intacto: sellado **79,5 %** en 4.160 pasos frente
  a 22,4 % revuelto; crecimiento 53,4 % → 79,5 %.
- Página 14.393 B sin red, regeneración byte-idéntica,
  220 frames sin errores, solo título superior.
- Vista previa actualizada sustituyendo solo
  `musica-clasica`; las otras 12 páginas intactas por hash.

**Vista previa privada actualizada:**
https://muse.ai/files/1206987052509189/29294345450264529/ygks13jqz9z1tsk0jidqtthv/web-nueva-wsplang-preview.html
— caduca el 2027-01-02; cualquiera con el enlace puede
abrirlo, no compartir; puede descargarse en vez de
abrirse: abrirlo desde Descargas.

## Límite honesto

El navegador exige un gesto para permitir sonido: la
animación arranca sola, el audio arranca al pulsar
«Escuchar» o tocar la demo. Sin altavoz/navegador real en
esta VM, se verificó la ruta WebAudio con stubs, no la
escucha física. Parche sin aplicar a la web pública.

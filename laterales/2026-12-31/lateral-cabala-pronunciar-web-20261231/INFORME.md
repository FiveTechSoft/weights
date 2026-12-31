# Informe lateral — cábala: botón pronunciar (2026-12-31)

Antonio: «puedes poner un boton para que pronuncie la palabra ?».

## Veredicto: POSITIVO, todo con MCP

`validate_plan` kind='lateral' 17/17 antes de medir, más
server_info y round_status de solo lectura. Fuera de la
cadena, ronda 187 intacta, nada encolado, sin push.

## Qué se hizo

Botón rojo grande «🔊 Pronunciar» junto a la palabra hebrea
(«🔊 Pronounce» en inglés, sigue el selector ES/EN). Al
pulsarlo, el navegador pronuncia la palabra actual con su
voz del sistema (Web Speech API): idioma he-IL, ritmo
lento 0,75, voz hebrea si el sistema la ofrece. Las
palabras conocidas (80 formas vocalizadas: presets y
diccionario) se pronuncian con niqqud para acertar las
vocales —חמה como חַמָּה, שלום como שָׁלוֹם—; una palabra
desconocida se pronuncia tal cual está escrita. Si no hay
voz hebrea o el navegador no soporta voz, se dice en
pantalla en ES/EN sin fingir que sonó. Sin red: la voz es
la del propio navegador.

## Puerta: 64/64

- Clic simulado en node con speechSynthesis falso: 1
  utterance «חַמָּה», lang he-IL, rate 0,75, voz hebrea
  elegida, cancel previo y speak 1 vez.
- Tras cambiar a שלום, el clic pronuncia «שָׁלוֹם» (la
  palabra nueva).
- Sin voz hebrea: aviso declarado. Sin speechSynthesis:
  aviso EN sin error. Etiquetas ES/EN correctas.
- No-regresión completa de pasadas anteriores: 22 letras
  alrededor, líneas por palabra al instante, ratón
  (hover/arrastre/clic), ES/EN y diccionario 81/82 con 12
  casos fijos, guematría חמה = 53, 231 puertas, clases
  3/7/12, 180 frames sin errores, página sin red, un h1.
- Sellado idéntico: aprendiz 107/211 (50,7 %) frente a
  revuelto 106/211 (50,2 %), bajo la puerta de aprendizaje
  como antes, sin reclamarla.

## Vista previa y enlace

Vista previa actualizada solo en cabala-tora (demás
páginas hash intacto, 14 páginas). Enlace entregado SOLO
de la página cábala:
https://muse.ai/files/1206987052509189/1744642653916834/8ksqbec1rx014q6nyzpkatdf/cabala-tora.html
— caduca el 2027-01-02; cualquiera con el enlace puede
abrirlo, no compartir; puede descargarse en vez de
abrirse: abrirlo desde Descargas.

## Límites honestos

Sin navegador real ni altavoz en esta VM: verificación por
node con speechSynthesis falso que graba la utterance. Que
suene y con qué calidad depende de que el navegador/sistema
de Antonio tenga voz hebrea; si no la tiene, la página lo
declara y puede sonar con otra voz o no sonar. Hebreo sin
vocalizar es ambiguo: solo palabras conocidas llevan
niqqud. Parche sin aplicar a la web pública.

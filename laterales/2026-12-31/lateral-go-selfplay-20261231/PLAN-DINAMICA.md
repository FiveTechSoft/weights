# Addenda pagina dinamica Go (2026-12-31)

Antonio anade: pagina del libro para ver Go jugando consigo
mismo modificando sus pesos conforme aprende, con parche de
pagina dinamica verificada, puerta antes. MCP real con
validate_plan kind='lateral' antes de medir esta addenda,
sin tocar la ronda en curso ni la cadena (sin_tocar_cadena), ronda 187 intacta, sin commit ni push por el agente lateral (sin_push), nada encolado a la cadena; la cadena elige (nada_encolado),
repo intacto, checkpoint results.json y pagina.html.

Brazos: pagina dinamica autonoma (HTML+JS sin dependencias)
generada desde los datos reales del experimento: tablero
7x7 reproducible jugada a jugada de una partida self-play
sellada de vida, selector de generacion, pesos de los 8
rasgos por generacion visibles cambiando tras cada
generacion, y resultados sellados. Parche para la web-libro
en parche/ sin aplicar al repo (espera cierre 187 como el
parche web-libro). Controles: control_revuelto y constante
del experimento principal; presupuesto de bytes a igual coste: artefacto 16 bytes.
Retenido_ood: los resultados sellados del plan principal.
metrica_secundaria: pesos por generacion, umbral de metrica secundaria declarado >= 1 peso distinto. umbral_numerico >= en cada clausula.
en la puerta. Parada: no ajustar datos para la pagina;
veredicto honesto. Riesgos: pagina estatica con datos
embebidos, no entrena en el navegador; declarar limite.

## Puerta pagina (declarada antes)

POSITIVO si todo:
1. pagina generada desde results.json sin cifras a mano:
   verificacion automatica de que cada cifra/peso embebido
   coincide con results.json.
2. replay legal: cada jugada de la partida mostrada es
   legal segun el motor y el tablero final coincide.
3. pesos por generacion visibles y distintos entre gen0 y
   gen final (modifica pesos conforme aprende).
4. HTML autonomo sin recursos externos, determinismo
   byte-identico al regenerar.
PARCIAL si cruzan 1 y 2. NEGATIVO en otro caso.

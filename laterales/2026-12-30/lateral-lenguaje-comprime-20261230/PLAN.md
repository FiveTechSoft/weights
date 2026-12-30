# Lateral lenguaje abierto: comprimir coste por palabra (2026-12-30)

Antonio el 2026-12-30 05:10 CET: siguiente pieza de lenguaje
abierto. La pieza anterior ató códigos desde 945 frases
reales en español: 16 bytes por palabra, vocabulario medio
131,5, artefacto 2128 B, sellado retenido_ood 45,8%,
control_revuelto 13,9%, I = 15,0. El cuello declarado fue
el coste en bytes por palabra. Esta pieza comprime ese
coste sin perder el sellado, para que I suba.
Definición operativa:
**I = (retenido_ood% − control_revuelto%) / bytes que viajan × 1000**.
Retorno y corrección: si una cláusula no cruza, volver al
último positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, más server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas,
determinismo repetido. Parada declarada: no se ajustan
semillas, corpus, vocabulario, tareas, brazos ni umbrales
tras ver resultados; veredicto honesto. Riesgos declarados
abajo.

## Diseño declarado

Mismo corpus, misma partición vida/sellado, mismo
vocabulario (frecuencia >= 8 en la vida), misma ventana
PPMI +-4 y mismas preguntas selladas que la corrección de
la pieza anterior: palabra enmascarada entre 8 candidatas
de frecuencia parecida (ventana +-15 rangos), 200 preguntas
por semilla, 10 semillas, azar 12,5%. Solo cambia cómo
viaja el código de cada palabra. Brazos de compresión
declarados antes de medir, todos sobre las mismas preguntas:

- base16: 16 dimensiones int8, 16 B/palabra (referencia).
- dim8_int8: 8 dimensiones int8, 8 B/palabra.
- dim16_int4: 16 dimensiones a 4 bits, 8 B/palabra.
- dim4_int8: 4 dimensiones int8, 4 B/palabra.
- dim8_int4: 8 dimensiones a 4 bits, 4 B/palabra.
- signo32: signo de 32 dimensiones, 1 bit cada una,
  4 B/palabra.
- pq4x16: cuantización de producto, código de 16
  dimensiones partido en 4 sub-vectores de 4, libro de
  16 centroides por sub-vector aprendido solo de la vida
  (k-means determinista), índice de 4 bits por sub-vector:
  2 B/palabra más el libro compartido de 256 B int8.
- pq2x16: 2 sub-vectores de 8, 16 centroides cada uno:
  1 B/palabra más libro compartido de 256 B int8.

Presupuesto de bytes a igual coste: bytes que viajan de
cada brazo: vocabulario × bytes por
palabra + libro compartido si lo hay + 16 B de escala,
contados en results.json; el léxico español compartido no
entra en I, como en la pieza anterior. control_revuelto
(barajado) viaja con los mismos bytes que el brazo elegido:
códigos permutados entre palabras.

Regla de elección declarada antes de medir: entre los
brazos comprimidos con coste efectivo <= 4,5 B/palabra
(bytes totales / vocabulario), el candidato es el de
mayor I medio. Se informan todos los brazos, también los
que pierden; la elección entre brazos declarados con
2000 preguntas selladas tiene sesgo de selección pequeño
y se declara como límite.

metrica_secundaria: sellado de cada brazo y pérdida en
puntos frente a base16 en las mismas preguntas, y rechazo
fuera de mundo: palabra desconocida no tiene código y se
rechaza siempre; umbral de metrica secundaria declarado
en la cláusula 4 de la puerta.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula, medias
de 10 semillas:
1. candidato retenido_ood >= 40% (perder como mucho unos
   6 puntos frente al 45,8% de la pieza anterior; azar 12,5%).
2. coste efectivo del candidato <= 4,5 B/palabra y
   controles control_revuelto, frecuencia y constante:
   retenido_ood <= 22% cada uno.
3. I del candidato >= 60 (cuatro veces el 15,0 anterior).
4. rechazo fuera de mundo >= 95%.
PARCIAL si cláusulas 1 y 4 cumplen. NEGATIVO en otro caso.
Determinismo repetido cifras idénticas salvo cpu_seconds.
Veredicto honesto (veredicto). Riesgos: corpus real pero
de dominio técnico y pequeño; forma dada = ventana, PPMI,
SVD, coseno y familia de compresión declarados; valores
descubiertos viviendo frases reales; elegir el mejor brazo
declarado sesga un poco I al alza; adivinar palabra
enmascarada entre 8 no es hablar español abierto ni LLM
real; palabra nueva sin vida no tiene código. Demuestra
si el código atado desde frases reales se puede comprimir
a una cuarta parte de bytes sin perder el sellado.
Siguiente pieza sin encolar: si la cadena elige.

Sin commit ni push por el agente lateral; nada encolado
a la cadena; la cadena elige.

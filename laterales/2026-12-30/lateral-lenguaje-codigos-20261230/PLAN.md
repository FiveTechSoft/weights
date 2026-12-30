# Lateral lenguaje abierto pieza 1: códigos desde frases reales (2026-12-30)

Antonio el 2026-12-30 04:46 CET: plan para mejorar lenguaje
abierto y agentes a trabajar. Pieza 1: códigos de palabra
obtenidos desde frases reales en español, no plantillas
inventadas ni categorías dadas. Definición operativa:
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
semillas, corpus, vocabulario, tareas ni umbrales tras ver
resultados; veredicto honesto. Riesgos declarados abajo.

## Diseño declarado

Corpus real: frases en español de los INFORME.md de las
laterales 2026-12-26 a 2026-12-29 ya preservadas (texto
real escrito, dominio técnico, no plantillas generadas por
una ley inventada para este experimento). Frases partidas
por semilla en vida (80%) y sellado retenido_ood (20%),
disjuntas. Vocabulario: palabras con frecuencia >= 8 en la
vida, sin palabras funcionales de una lista cerrada
declarada en el código. Código de cada palabra: vector de
contexto PPMI con ventana +-4 en la vida, reducido por SVD
a 16 dimensiones y cuantizado int8: 16 bytes por palabra
que viajan, más 16 bytes de escala. Sin gradiente, sin
categorías con nombre, sin gramática dada: solo contar
co-ocurrencias y elaborar el código.

Tarea sellada retenido_ood: en frases selladas nunca
vividas, se enmascara una palabra del vocabulario y se dan
8 candidatas (la verdadera + 7 de frecuencia parecida en
la vida, semilla fija). El aprendiz elige la candidata cuyo
código más se parece (coseno) al centroide de códigos de
las palabras de contexto de la frase. Azar = 12,5%.
200 preguntas por semilla, 10 semillas.
metrica_secundaria: vecinos más cercanos de palabras
sonda declaradas (inspección cualitativa, sin umbral) y
rechazo fuera de mundo: palabra desconocida no tiene código
y se rechaza siempre; umbral de metrica secundaria
declarado en la cláusula 4 de la puerta.

Brazos, mismas preguntas selladas:
- candidato: códigos PPMI+SVD desde frases reales.
- control_revuelto (barajado): mismos bytes, códigos
  permutados entre palabras.
- frecuencia: siempre la candidata más frecuente en vida.
- constante: siempre la primera candidata.

Presupuesto de bytes a igual coste: bytes que viajan: vocabulario × 16 + 16 de escala,
declarados y contados en results.json; el léxico español
compartido no entra en I, como en puente de palabras.
control_revuelto viaja con los mismos bytes.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula, medias
de 10 semillas:
1. candidato retenido_ood >= 35% (azar 12,5%).
2. controles control_revuelto, frecuencia y constante:
   retenido_ood <= 22% cada uno.
3. I > 0 con bytes declarados.
4. rechazo fuera de mundo >= 95%.
PARCIAL si cláusulas 1 y 4 cumplen. NEGATIVO en otro caso.
Determinismo repetido cifras idénticas salvo cpu_seconds.
Veredicto honesto (veredicto). Riesgos: corpus real pero
de dominio técnico y pequeño; forma dada = ventana, PPMI,
SVD y coseno declarados; valores descubiertos viviendo
frases reales; predecir palabra enmascarada entre 8 no es
hablar español abierto ni LLM real; palabra nueva sin vida
no tiene código. Demuestra si el código atado desde frases
reales deduce contexto nunca vivido y a qué coste en bytes.
Siguiente pieza sin encolar: primitivas descubiertas y
composición abierta, si la cadena elige.

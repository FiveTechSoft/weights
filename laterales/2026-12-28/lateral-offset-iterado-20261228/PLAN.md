# Lateral offset iterado: nombres <-> offset de contexto (2026-12-28)

Antonio el 2026-12-28: "push y continua" tras deriva doble
POSITIVO 4/4 en dos peldaños (preservada main a75d835) y
offset secundario NEGATIVO (nivel 3 41,20% frente a todo
78,77%): el re-etiquetado de nombres se hizo antes, bajo
offset ya derivado, y confundió deriva de nombres con deriva
de offset. Siguiente pieza propuesta y ordenada, sin encolar:
iterar nombres<->offset hasta validar, con puerta propia,
sobre tres puertas + vectores offset, modelo mayor 96
símbolos / 4 contextos / nivel 3 (398 B que viajan).
Pregunta: ¿el ascenso por coordenadas nombres<->offset, con
rollback por ronda si la validación no mejora, deshace la
confusión que una sola pasada no deshizo?

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit ni push, nada_encolado, repo weights
intacto, sin tocar roadmap, MCP del repo,
tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, más server_info y
round_status de solo lectura como trabajo real; fricción o
mejora que el uso revele se anota en INFORME.md sin modificar
el repo. Checkpoint: results.json. Presupuesto CPU segundos:
una corrida de 2 brazos x 10 semillas y repetición de
determinismo del brazo principal.

## Mundo y deriva declarados

Mismo mundo que el modelo mayor y la deriva doble: 96
símbolos (12 valores x 8 alias), 4 contextos z=0..3, niveles
1-3, ruido 5%. Ley del padre, no dada al artefacto: nivel 1
clase = (v[x] + (1+z)*v[y]) mod 12; nivel 2 compone A + 2B
mod 12; nivel 3 compone C + 2D mod 12. Vida del padre 4800
experiencias por nivel. Artefacto del padre idéntico al
modelo mayor: fase descubierta sin backprop, E dim2 int8,
coseno + offset por contexto, tablas de composición nivel 2
y 3 heredadas congeladas, 398 B que viajan (presupuesto de
bytes a igual coste; la adaptación local del heredero no
viaja, misma convención).

Heredero: deriva de nombres 32 símbolos permutados, como
antes, MAS deriva del offset de contexto: la ley nivel 1 del
heredero suma delta[z] clases según z; coeficientes niveles
2 y 3 con la ley del padre.
- Brazo principal (el de la puerta): delta = [0, 3, 3, 6],
  el mismo que dio NEGATIVO 41,20% en una pasada.
- Brazo secundario (metrica_secundaria, no puerta, mismos
  umbrales reportados): delta = [2, 5, 1, 4], ningún contexto
  intacto, para no depender de un ancla z=0 sana.
Vida escasa del heredero, igual en todos los brazos: sonda
nivel 1 de 2400 (1800 asignar / 600 validar), sonda nivel 2
de 900 (600 asignar / 300 validar) y sonda nivel 3 de 900
(600/300). Es la única vida nueva.
retenido_ood: nivel 1 parejas nunca vividas (1/4 apartadas)
x 4 contextos; nivel 2 y 3, 2000 prompts nunca vividos por
semilla y nivel, verdad bajo la ley y los nombres del
heredero. Azar 8,3%. Semillas 0..9, medias. Interrogatorio
semilla 7.

## Candidato declarado: iterar nombres<->offset con rollback

Punto de partida idéntico al método de una pasada: nombres
re-etiquetados con offsets heredados (mismo algoritmo de
puntuación, rollback a identidad si no mejora en validación
nivel 1). Después, hasta 6 rondas de ascenso por coordenadas,
parando si validación nivel 1 >= 93% (techo del ruido 5%):
1. Offset: re-estima los offsets por contexto desde la sonda
   nivel 1 asignar dadas las filas actuales (media circular
   de fase frente a clase, misma fórmula que la construcción,
   E y prototipos congelados).
2. Nombres: re-etiqueta filas con los offsets nuevos, mismo
   algoritmo de puntuación pero arrancando de las filas
   actuales en vez de identidad.
3. Rollback de ronda: la ronda (filas + offsets nuevos) solo
   se acepta si validación nivel 1 mejora estrictamente; si
   no, se revierte entera y la iteración para.
Resuelto nombres<->offset, detección de peldaños de abajo
arriba como en deriva doble: valida tabla nivel 2 sobre
sonda nivel 2 validar (300); si < 85% re-elabora solo esa
tabla por mayoría desde sonda nivel 2 asignar (600), rollback
si no mejora; igual nivel 3 ya con nivel 2 resuelto. Se
registran rondas aceptadas, rollbacks de iteración y
peldaños re-elaborados: especificidad es parte de la puerta.

Brazos comparadores, misma vida escasa del heredero:
- una_pasada: método anterior exacto (nombres, luego offset
  una vez si valida < 85% con rollback, luego peldaños); el
  que dio 41,20% nivel 3 en el brazo principal.
- sin_rollback: ablación del candidato, 6 rondas fijas
  nombres<->offset aceptadas siempre, sin guarda de
  validación ni parada por techo; luego peldaños igual.
- todo: re-elaborar todo desde la vida escasa del heredero
  (fase, E, offsets y ambas tablas desde las sondas asignar,
  sin heredar nada del padre).
- barajado (control_revuelto): candidato con los offsets
  rotados un contexto (z -> z+1); si la iteración es
  decorativa, rotar el offset no debe doler.
- constante: clase de reserva nivel 3.
Rechazo fuera de mundo 100% exigido, cero alucinación.
Supervivencia energía 20/+1/-3 sobre retenido nivel 3 y
dolores por 100, metrica_secundaria derivada como antes.

## Puerta (declarada antes, no se mueve; brazo principal)

POSITIVO si todo, umbral_numerico en cada cláusula, medias
10 semillas salvo rechazo:
1. Candidato retenido_ood nivel 3 >= 85%, nivel 2 >= 85% y
   nivel 1 >= 90%.
2. Candidato >= una_pasada + 20 puntos nivel 3; dolores
   <= 15/100; supervivencia >= 90% sin cobrarla.
3. La iteración paga y es específica: barajado <= 25% nivel
   3; candidato >= todo - 5 puntos nivel 3; rondas de
   iteración aceptadas media entre 1 y 6; peldaños nivel 2/3
   re-elaborados media <= 1,0 (la ley de composición no
   derivó: tocarlos sería error propagado, el rollback debe
   protegerlos casi siempre).
4. Bytes <= 1536; constante <= 25%; rechazo fuera de mundo 100%.
PARCIAL si nivel 3 >= 70% con rechazo 100% y barajado <= 25%.
NEGATIVO en otro caso. Veredicto honesto (veredicto); parada
declarada (parada): no se ajustan semillas, vidas, sondas,
deriva, ruido, dim, rondas máximas 6, techo 93%, umbral de
detección 85% ni umbrales tras ver resultados; el brazo
principal se repite una vez para verificar determinismo y
cifras idénticas salvo cpu_seconds.
Riesgos: orden circular de etiquetas, forma factorizada y
rotación dadas, composición por tablas no vectorial, deriva
de offset en un mundo hecho a la medida de la simetría
circular, alias exactos, tres peldaños no son lenguaje,
supervivencia derivada, sondas del heredero declaradas (sin
ellas la detección es ciega), ascenso por coordenadas puede
quedar en óptimo local nombres/offset mutuamente
consistentes pero falsos, re-etiquetado voraz por símbolo no
es óptimo conjunto. Siguiente pieza sin encolar según dónde
rompa: mundo texto con deriva de vocabulario y de ley,
deriva gradual, ley que cambia de forma, o las tres puertas
en la semilla larga si la cadena lo elige.

# Lateral deriva doble: dos peldaños a la vez y offset de contexto (2026-12-28)

Antonio el 2026-12-28 10:55 CET: "push y continua" tras deriva
de ley POSITIVO 4/4 (un coeficiente en un peldaño). Siguiente
pieza de generalización ya propuesta, sin encolar: deriva
simultánea en dos peldaños y deriva del offset de contexto,
sobre tres puertas + vectores offset, modelo mayor 96
símbolos / 4 contextos / nivel 3 (398 B que viajan). Pregunta:
cuando dos cosas fallan a la vez, ¿detecta de abajo arriba
qué peldaños dejaron de validar, re-elabora solo esos con vida
escasa, congela el resto y hace rollback si la validación
empeora?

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

Mismo mundo que el modelo mayor: 96 símbolos (12 valores x 8
alias), 4 contextos z=0..3, niveles 1-3, ruido 5%. Ley del
padre, no dada al artefacto: nivel 1 clase = (v[x] + (1+z)*v[y])
mod 12; nivel 2 compone A + 2B mod 12; nivel 3 compone
C + 2D mod 12. Vida del padre 4800 experiencias por nivel.
Artefacto del padre idéntico al modelo mayor: fase descubierta
sin backprop, E dim2 int8, coseno + offset por contexto,
tablas de composición nivel 2 y 3 heredadas congeladas,
398 B que viajan (presupuesto de bytes a igual coste; la
adaptación local del heredero no viaja, misma convención).

Heredero: deriva de nombres 32 símbolos permutados, como
antes, MAS:
- Brazo principal (el de la puerta): deriva simultánea en dos
  peldaños, coeficiente nivel 2 cambia 2 -> 3 (A + 3B) Y
  coeficiente nivel 3 cambia 2 -> 3 (C + 3D) a la vez; nivel 1
  con la ley del padre.
- Brazo secundario (metrica_secundaria, no puerta, mismos
  umbrales reportados): deriva del offset de contexto, la ley
  nivel 1 del heredero suma delta[z] clases con
  delta = [0, 3, 3, 6] según z; coeficientes niveles 2 y 3
  con la ley del padre.
Vida escasa del heredero, igual en todos los brazos: sonda
nivel 1 de 2400 (1800 asignar / 600 validar), sonda nivel 2
de 900 (600 asignar / 300 validar) y sonda nivel 3 de 900
(600/300). Es vida escasa frente a los 4800 por nivel del
padre, y es la única vida nueva: sin ella no hay forma de
detectar qué peldaños dejaron de validar.
retenido_ood: nivel 1 parejas nunca vividas (1/4 apartadas)
x 4 contextos; nivel 2 y 3, 2000 prompts nunca vividos por
semilla y nivel, verdad bajo la ley y los nombres del
heredero. Azar 8,3%. Semillas 0..9, medias. Interrogatorio
semilla 7.

## Candidato declarado: detectar de abajo arriba, re-elaborar solo lo que falla

1. Nombres: re-etiqueta filas de embedding con la sonda nivel
   1 asignar (mismo algoritmo que antes), rollback a identidad
   si no mejora en validación nivel 1.
2. Offset de contexto: valida nivel 1 ya re-etiquetado sobre
   sonda nivel 1 validar (600). Si acierto < 85%, el offset
   dejó de validar: re-estima solo los offsets por contexto
   desde la sonda nivel 1 asignar (media circular de fase
   frente a clase, misma fórmula que la construcción, E y
   prototipos congelados). Rollback a offsets heredados si no
   mejora en validación nivel 1. Si valida >= 85%, offsets
   congelados intactos.
3. Peldaño nivel 2: valida la tabla heredada sobre sonda
   nivel 2 validar (300) ya con nombres y offset resueltos.
   Si < 85%, re-elabora solo la tabla nivel 2 por mayoría
   sobre clases nivel 1 predichas en sonda nivel 2 asignar
   (600), rollback si no mejora en validación nivel 2.
4. Peldaño nivel 3: igual de abajo arriba ya con nivel 2
   resuelto: solo si valida < 85% re-elabora solo la tabla
   nivel 3 desde sonda nivel 3 asignar, rollback si no mejora.
Se registra qué peldaños se re-elaboraron por semilla
(offset, nivel 2, nivel 3): especificidad de la detección es
parte de la puerta.

Brazos comparadores, misma vida escasa del heredero:
- nada: herencia de nombres solo (re-etiquetar + rollback),
  offsets y tablas congelados; método de hoy ante deriva.
- todo: re-elaborar todo desde la vida escasa del heredero
  (fase, E, offsets y ambas tablas desde las sondas asignar,
  sin heredar nada del padre).
- barajado (control_revuelto): candidato con las entradas de
  la primera tabla re-elaborada permutadas (semilla
  60000+semilla), o offsets permutados entre contextos si solo
  se re-elaboró el offset; si la re-elaboración es decorativa,
  barajarla no debe doler.
- constante: clase de reserva nivel 3.
Rechazo fuera de mundo 100% exigido, cero alucinación.
Supervivencia energía 20/+1/-3 sobre retenido nivel 3 y
dolores por 100, metrica_secundaria derivada como antes.

## Puerta (declarada antes, no se mueve; brazo principal deriva doble)

POSITIVO si todo, umbral_numerico en cada cláusula, medias 10
semillas salvo rechazo:
1. Candidato retenido_ood nivel 3 >= 85%, nivel 2 >= 85% y
   nivel 1 >= 90%.
2. Candidato >= nada + 20 puntos nivel 3; dolores <= 15/100;
   supervivencia >= 90% sin cobrarla.
3. Solo los peldaños que fallan: barajado <= 25% nivel 3;
   candidato >= todo - 5 puntos nivel 3; peldaños
   re-elaborados media <= 2,5 por semilla y tablas nivel 2 y
   nivel 3 re-elaboradas en >= 90% de semillas cada una (la
   deriva era en ambos: no tocar uno sería no haber detectado
   dónde; tocar el offset sano también contaría en la media).
4. Bytes <= 1536; constante <= 25%; rechazo fuera de mundo 100%.
PARCIAL si nivel 3 >= 70% con rechazo 100% y barajado <= 25%.
NEGATIVO en otro caso. Veredicto honesto (veredicto); parada
declarada (parada): no se ajustan semillas, vidas, sondas,
deriva, ruido, dim, umbral de detección 85% ni umbrales tras
ver resultados; el brazo principal se repite una vez para
verificar determinismo y cifras idénticas salvo cpu_seconds.
Riesgos: orden circular de etiquetas, forma factorizada y
rotación dadas, composición por tablas no vectorial, deriva
de coeficientes enteros y de offset en un mundo hecho a la
medida de la simetría circular, alias exactos, tres peldaños
no son lenguaje, supervivencia derivada, sondas del heredero
declaradas (sin ellas la detección es ciega), re-elaboración
por mayoría sobre tabla 12x12 con 600 experiencias ruidosas
puede dejar celdas sin ver y el error se compone en dos
peldaños, re-etiquetado de nombres bajo offset derivado puede
confundirse con la deriva de nombres. Siguiente pieza sin
encolar según dónde rompa: mundo texto con deriva de
vocabulario y de ley, deriva gradual, ley que cambia de
forma, o las tres puertas en la semilla larga si la cadena
lo elige.

# Lateral otra opción: nivel 4 (y 5) sin sonda propia (2026-12-28)

Antonio el 2026-12-28 11:07 CET: "volvamos al ultimo paso
positivo y busquemos otra opcion". Último positivo claro:
offset iterado POSITIVO 4/4, nivel 3 92,50% (preservado main
be02d2f); paciencia PARCIAL y mundo texto NEGATIVO no mandan.
Otra opción elegida, distinta de ambas: **más peldaños sin
sonda propia**. El padre elabora nivel 4 y nivel 5 (tablas de
composición congeladas que viajan); el heredero, con deriva de
nombres 32 más deriva de offset, solo recibe sondas escasas de
niveles 1-3 y adapta nombres<->offset iterando con rollback
(método positivo) y peldaños 2/3 de abajo arriba. Nivel 4 y 5
no reciben ni una experiencia del heredero: si compone, es la
escalera heredada entera trabajando sobre nombres nuevos.
Pregunta: ¿la composición heredada aguanta dos peldaños más
allá de donde el heredero vivió, o el error se compone y muere?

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
2 brazos x 10 semillas y repetición de determinismo del
principal.

## Mundo y deriva declarados

Mismo mundo que modelo mayor / offset iterado: 96 símbolos
(12 valores x 8 alias), 4 contextos z=0..3, ruido 5%. Ley del
padre, no dada al artefacto: nivel 1 clase = (v[x] + (1+z)*v[y])
mod 12; cada nivel k>1 compone A + 2B mod 12 de dos mitades
nivel k-1. Vida del padre 4800 experiencias por nivel, niveles
1-5. Artefacto del padre: fase descubierta sin backprop, E
dim2 int8, coseno + offset por contexto, tablas de composición
niveles 2-5 heredadas congeladas (72 B por tabla densa 12x12
nibbles + 1 B reserva cada una): 398 B hasta nivel 3, 471 B
hasta nivel 4, 544 B hasta nivel 5 que viajan (presupuesto de
bytes a igual coste; la adaptación local del heredero no viaja,
misma convención).

Heredero: deriva de nombres 32 símbolos permutados MAS deriva
del offset de contexto delta[z] clases en nivel 1; coeficientes
de composición con la ley del padre.
- Brazo principal (el de la puerta): delta = [0, 3, 3, 6], el
  del positivo offset iterado.
- Brazo secundario (metrica_secundaria, no puerta, mismos
  umbrales reportados): delta = [2, 5, 1, 4], ningún contexto
  intacto.
Vida escasa del heredero, igual en todos los brazos salvo lo
declarado en todo: sonda nivel 1 de 2400 (1800 asignar / 600
validar), sonda nivel 2 de 900 (600/300), sonda nivel 3 de 900
(600/300). **Sonda nivel 4 y 5 del heredero: cero experiencias
para el candidato**; es la cláusula central. retenido_ood:
nivel 1 parejas nunca vividas (1/4 apartadas) x 4 contextos;
niveles 2-5, 2000 prompts nunca vividos por semilla y nivel,
verdad bajo la ley y los nombres del heredero. Azar 8,3%.
Semillas 0..9, medias. Interrogatorio semilla 7.

## Candidato declarado

Idéntico al método positivo: nombres re-etiquetados con offsets
heredados (rollback a identidad si no mejora validación nivel
1); hasta 6 rondas ascenso por coordenadas offset->nombres,
ronda aceptada solo si validación nivel 1 mejora estrictamente
(rollback entero si no), parada techo 93%; peldaños 2 y 3 de
abajo arriba con detección < 85% y rollback. Tablas nivel 4 y
5 congeladas heredadas, jamás tocadas ni validadas con vida del
heredero.

Brazos comparadores y controles, misma vida escasa del heredero:
- una_pasada: método anterior al positivo (nombres, offset una
  vez si valida < 85% con rollback, peldaños 2/3); tablas 4/5
  congeladas igual. Mide cuánto del nivel 4 viene de iterar.
- ciego: herencia ciega, sin adaptar nombres ni offset.
- todo_con_sonda4: re-elaborar todo desde la vida escasa del
  heredero (fase, E, offsets, tablas 2/3) **más sonda nivel 4
  escasa de 900 (600 asignar / 300 validar) que el candidato no
  tiene**, tabla 4 por mayoría desde asignar; nivel 5 no se le
  mide (sin tabla 5 propia ni heredada: sería otra comparación).
  Si heredar sin sonda empata o gana a re-elaborar con sonda,
  la escalera viaja.
- barajado (control_revuelto): candidato con offsets rotados un
  contexto (z -> z+1); si componer nivel 4 es decorativo, rotar
  no debe doler.
- constante: clase de reserva nivel 4.
Rechazo fuera de mundo 100% exigido, cero alucinación.
Supervivencia energía 20/+1/-3 sobre retenido nivel 4 y dolores
por 100, metrica_secundaria derivada como antes. Nivel 5 del
candidato/una_pasada/ciego/barajado/constante: metrica_secundaria
declarada, no puerta, para ver dónde se compone el error.

## Puerta (declarada antes, no se mueve; brazo principal)

POSITIVO si todo, umbral_numerico en cada cláusula, medias 10
semillas salvo rechazo:
1. Candidato retenido_ood nivel 4 >= 85% sin sonda nivel 4,
   con nivel 3 >= 85% y nivel 1 >= 90% (la base positiva se
   reproduce).
2. Candidato >= una_pasada + 20 puntos nivel 4; dolores
   <= 15/100 nivel 4; supervivencia >= 90% sin cobrarla.
3. La escalera heredada paga: barajado <= 25% nivel 4;
   candidato >= todo_con_sonda4 - 5 puntos nivel 4 pese a no
   tener sonda nivel 4; peldaños 2/3 re-elaborados media
   <= 1,0 (especificidad como en el positivo).
4. Bytes <= 1536; constante <= 25% nivel 4; rechazo fuera de
   mundo 100%.
PARCIAL si nivel 4 >= 70% con rechazo 100% y barajado <= 25%.
NEGATIVO en otro caso. Veredicto honesto (veredicto); parada
declarada (parada): no se ajustan semillas, vidas, sondas,
deriva, ruido, dim, rondas máximas 6, techo 93%, umbral de
detección 85% ni umbrales tras ver resultados; el brazo
principal se repite una vez para verificar determinismo y
cifras idénticas salvo cpu_seconds.
Riesgos: orden circular de etiquetas, forma factorizada y
rotación dadas, composición por tablas no vectorial, alias
exactos, cinco peldaños no son lenguaje, supervivencia
derivada, sondas del heredero declaradas (sin ellas la
adaptación es ciega), óptimo local nombres/offset atrapa ~1/10
semillas y su error se compone en niveles 4/5, tabla densa
12x12 supone clases discretas pocas. Siguiente pieza sin
encolar según dónde rompa: nivel 6+ / ancho mayor, deriva de
ley en peldaño alto sin sonda, o las tres puertas en la semilla
larga si la cadena lo elige.

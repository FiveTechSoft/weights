# Lateral anadir forma usando geometria (2026-12-29)

Antonio el 2026-12-29 10:13 CET: «Como anadimos forma
usando geometria?» y «Hazlo y verifica». Desde la
geometria compleja de 139 nodos (centro mas 6 anillos
480/raiz2^k, 24 angulos cada 15 grados, hueco al sur) se
anaden relaciones una a una y se verifica cada anadido:
etapa 0 base dentro (radio menor); 1 +anillo
(comparten_radio); 2 +estrella {24/5} (salto +75 grados);
3 +espejo norte-sur; 4 +giro90; 5 +hueco (parejas
separadas por el hueco sur y rechazo de afirmaciones al
sur); 6 +composicion (doble_salto5 = salto5 compuesto
consigo, doble_radio = raiz2 compuesto consigo, y opuesto
deducible componiendo giro90 dos veces); 7 +redundante
(opuesto declarado aparte: ya deducible en la etapa 6,
para medir saturacion). Definicion operativa: **I =
(retenido_ood% - control_revuelto%) / bytes que viajan
x 1000**, y alcance = frases verdaderas distintas
deducibles con las relaciones de la etapa, con
combinaciones por byte. Retorno y correccion: si una
clausula no cruza, volver al ultimo positivo, cambiar una
cosa con puerta nueva declarada antes en
PLAN-CORRECCION.md y repetir sin mover esta puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas,
determinismo repetido. Parada declarada: no se ajustan
semillas, geometria, palabras, relaciones ni umbrales tras
ver resultados; veredicto honesto. Riesgos declarados abajo.

## Geometria, etapas y bytes (declarado antes)

139 nodos y 139 palabras atadas con permutacion por
semilla (lexico compartido aparte, no entra en I; el
significado no ayuda). Relaciones calculadas de las
coordenadas, no listadas a mano por pareja. Bytes que
viajan declarados: receta base 9 bytes (radio base,
cociente, anillos, angulos, hueco) mas 1 byte por familia
de relacion anadida: etapa 0 = 10 bytes, etapa 7 = 17
bytes; el control_revuelto viaja con los mismos bytes de
cada etapa. Alcance contado exacto por enumeracion de
parejas verdaderas de las relaciones acumuladas (opuesto
cuenta ya en la etapa 6 por composicion, por eso la
etapa 7 no anade alcance).

## Brazos y tareas

- receta por etapa: juzga frases selladas de las
  relaciones acumuladas hasta esa etapa, nunca enumeradas
  en la receta.
- control_revuelto: misma receta y bytes, palabras
  permutadas entre nodos.
- constante: acepta siempre.
Juicio sellado identico entre brazos por semilla y etapa:
600 frases (300 verdaderas + 300 con una violacion),
retenido_ood = acierto de juicio. metrica_secundaria:
rechazo del hueco sur, 100 frases que afirman un nodo al
sur; umbral de metrica secundaria declarado en la
clausula 5. Presupuesto de
bytes a igual coste entre receta y revuelto en cada etapa.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula, medias
de 10 semillas:
1. receta retenido_ood >= 99% en cada etapa 0..7.
2. control_revuelto <= 65% y constante <= 65% en cada
   etapa; I de la receta > 0 en cada etapa.
3. alcance crece estrictamente en cada etapa 1..6 y
   combinaciones/byte de la etapa 6 > etapa 0.
4. saturacion: ganancia de alcance de la etapa 7 < 1%
   sobre la etapa 6 e I etapa 7 < I etapa 6.
5. rechazo hueco sur >= 95% desde la etapa 5.
PARCIAL si cruzan 1-3 pero no 4 o 5. NEGATIVO en otro
caso. Determinismo repetido cifras identicas salvo
cpu_seconds. Veredicto honesto (veredicto). Riesgos: la
receta, las familias de relacion y el algebra se dan
(forma dada); palabras atadas por nosotros; mundo
miniatura de 139 nodos, no espanol abierto ni LLM real;
I por byte puede caer al anadir bytes aunque el alcance
crezca: se reportan ambas. Siguiente pieza sin encolar:
descubrir las familias desde frases vividas, si la cadena
elige.

# Lateral geometria compleja: frases y musica (2026-12-29)

Antonio el 2026-12-29 10:05-10:06 CET: «Escala a formas
geometricas mucho mas complejas» y «genera frases y musica
desde ahi». Escala de la lapida (24 nodos, lateral-puente-
geometria-20261229) a una forma mucho mas compleja: centro
mas 6 anillos concentricos de radios 480/raiz2^k (k=0..5),
24 angulos por anillo cada 15 grados con hueco al sur en
cada anillo: 139 nodos. Dentro viven a la vez el cuadrado
y el octogono (multiplos de 45 grados), las estrellas
{24/5} (salto de 75 grados) y {24/7} (salto de 105 grados),
la simetria de espejo norte-sur y el giro de 90 grados.
Las palabras espanolas se atan a nodos; las frases nacen de
relaciones calculadas de las coordenadas (dentro,
comparten_radio, vecino, salto5, salto7, doble_salto5,
opuesto, giro90, espejo, doble_radio, raiz2_radio), no de
categorias semanticas inventadas. La musica nace del mismo
recorrido geometrico: caminar la estrella {24/5} bajando
anillos, angulo a grado de escala, anillo a registro,
cadencia al centro; se entrega MIDI y MP3 piano desde la
misma estructura. Definicion operativa: **I =
(retenido_ood% - control_revuelto%) / bytes que viajan
x 1000**. Retorno y correccion: si una clausula no cruza,
volver al ultimo positivo, cambiar una cosa con puerta nueva
declarada antes en PLAN-CORRECCION.md y repetir sin mover
esta puerta.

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

## Geometria y nodos (declarado antes)

139 nodos con coordenadas calculadas de la receta: centro
(0,0); 6 anillos radios 480, 480/raiz2, 240, 240/raiz2,
120, 120/raiz2; en cada anillo 23 puntos cada 15 grados
desde el norte con hueco al sur (270 grados, sin nodo).
139 palabras espanolas se atan a los nodos con permutacion
por semilla (lexico compartido, se reporta aparte y no
entra en I; la permutacion evita que el significado de la
palabra ayude). Relaciones calculadas de las coordenadas,
no listadas a mano por pareja: dentro (radio menor),
comparten_radio (mismo anillo), vecino (mismo anillo y
15 grados), salto5 (+75 grados, estrella {24/5}), salto7
(+105 grados, estrella {24/7}), doble_salto5 (+150 grados),
opuesto (180 grados), giro90 (+90 grados), espejo
(reflexion norte-sur, angulo a 180-angulo, mismo anillo),
doble_radio (cociente de radios = 2, dos anillos),
raiz2_radio (cociente = raiz2, un anillo). Plantillas de
frase declaradas por relacion. Alcance: parejas verdaderas
totales de todas las relaciones = frases deducibles de la
receta; combinaciones por byte declaradas en el informe.

## Brazos

- receta: artefacto de bytes que viajan = receta geometrica
  compacta (base 480, cociente raiz2, 6 anillos, 24 angulos,
  hueco sur, pasos 5 y 7, espejo y giro: 16 bytes
  declarados). Regenera coordenadas y genera/juzga frases
  selladas nunca enumeradas; genera tambien la melodia.
- aprendiz: vive solo frases base (dentro entre anillos
  vecinos, comparten_radio eslabones, vecino y opuesto en un
  sentido, salto5 completo, raiz2_radio mismo angulo) y
  deduce las selladas por algebra de relaciones declarada
  (transitividad, simetria, composicion salto5+salto5=
  doble_salto5, salto5+vecino=giro90, raiz2*raiz2=
  doble_radio). Bytes que viajan: grafo aprendido compacto
  declarado en el informe. Sin gradiente; experiencia
  contada.
- controles: control_revuelto (misma receta y bytes,
  palabras permutadas entre nodos: la geometria apunta a
  palabras equivocadas), tabla memorizada de frases vividas
  exactas, constante (acepta siempre y no genera).

Tareas selladas identicas entre brazos por semilla:
generacion 300 (dada palabra y relacion, producir palabra
objetivo de una pareja sellada nunca vivida ni enumerada en
la receta) y juicio 600 (300 frases selladas verdaderas +
300 con una violacion), retenido_ood media de generacion y
juicio. metrica_secundaria: rechazo del hueco sur y fuera
de mundo, 100 frases que afirman un punto al sur o usan
palabra desconocida; umbral de metrica secundaria declarado
en la clausula 3. Presupuesto de bytes a igual coste: la
receta declara 16 bytes y el revuelto los mismos 16; el
aprendiz declara su grafo compacto y la tabla sus frases
exactas, contados con la misma formula en el informe.
Musica: recorrido estrella {24/5} bajando anillos y vuelta,
angulo a grado pentatonico, anillo a octava, bajo alberti
desde el anillo, cadencia al centro; MIDI formato 1 y MP3
piano sintetizado verificados (notas, duracion, en escala).

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula, medias
de 10 semillas:
1. receta y aprendiz: retenido_ood >= 90% (generacion y
   juicio por separado >= 85%).
2. control_revuelto, tabla y constante <= 65% de
   retenido_ood; I de la receta > 0.
3. rechazo hueco sur / fuera de mundo >= 95% en receta y
   aprendiz.
4. las relaciones selladas deducidas no aparecen entre las
   frases vividas ni enumeradas en la receta (verificado
   por construccion: 0 solapes).
5. musica: MIDI valido reparseado con >= 200 notas, 100%
   en escala, MP3 generado con duracion >= 30 segundos.
PARCIAL si solo la receta cruza la clausula 1. NEGATIVO en
otro caso. Determinismo repetido cifras identicas salvo
cpu_seconds. Veredicto honesto (veredicto). Riesgos: la
receta geometrica, las plantillas y el algebra se dan
(forma dada); las palabras se atan por nosotros y su
significado no aporta; mundo miniatura de 139 nodos, no
espanol abierto ni LLM real; la escala musical pentatonica
se da, el gusto no se mide. Siguiente pieza sin encolar:
descubrir la receta desde frases vividas sin darla, si la
cadena elige.

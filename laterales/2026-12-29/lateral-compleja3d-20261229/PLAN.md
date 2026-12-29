# Lateral compleja 3D: poliedros, capas, frases y musica (2026-12-29)

Antonio el 2026-12-29 10:58-10:59 CET: «sigue construyendo
mas y mas complejas», «lo mas complejas que puedas».
Compleja 1: geometria 3D. De la forma plana compleja
(139 nodos, lateral-geometria-compleja-20261229) a una
esfera geodésica icosaédrica en 3D: centro mas 4 capas
esféricas concéntricas de radios 640/raiz2^k (k=0..3),
cada capa es la subdivisión geodésica de frecuencia 3 del
icosaedro: 92 direcciones por capa (12 vértices del
icosaedro, aristas trisecadas, caras subdivididas),
369 nodos en total. Dentro viven a la vez el icosaedro,
su dual el dodecaedro (centros de cara), las aristas
geodésicas, la antípoda, el espejo ecuatorial (z a -z),
el giro de 72 grados alrededor de un eje vértice
(simetría quíntuple del icosaedro), los anillos radiales
misma dirección entre capas y las estrellas de salto2
(vecinos de vecinos). Las expresiones españolas se atan a
nodos; las frases nacen de relaciones calculadas de las
coordenadas 3D (dentro, misma_capa, arista, salto2,
antipoda, espejo, giro72, doble_radio, raiz2_radio,
misma_direccion), no de categorías semánticas inventadas.
La música nace del mismo recorrido: órbita del giro72 con
descenso radial entre capas, longitud a grado pentatónico,
capa a registro por octavas, bajo alberti, cadencia al
centro; MIDI y MP3 piano desde la misma estructura.
Definición operativa: **I = (retenido_ood% -
control_revuelto%) / bytes que viajan x 1000**. Retorno y
corrección: si una cláusula no cruza, volver al último
positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta
puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas,
determinismo repetido. Parada declarada: no se ajustan
semillas, geometría, palabras, relaciones ni umbrales tras
ver resultados; veredicto honesto. Riesgos declarados abajo.

## Geometría y nodos (declarado antes)

369 nodos con coordenadas calculadas de la receta: centro
(0,0,0); 4 capas radios 640, 640/raiz2, 320, 320/raiz2;
en cada capa 92 direcciones de la subdivisión geodésica
frecuencia 3 del icosaedro (vértices (0,+-1,+-phi) y
permutaciones cíclicas, normalizados; cada cara subdividida
en 9 y proyectada a la esfera). 369 expresiones españolas
(raíz + calificativo) se atan a los nodos con permutación
por semilla (léxico compartido, se reporta aparte y no
entra en I; la permutación evita que el significado de la
palabra ayude). Relaciones calculadas de las coordenadas,
no listadas a mano por pareja: dentro (radio menor),
misma_capa (misma capa, distinto nodo), arista (distancia
angular mínima dentro de la capa, vecinos geodésicos),
salto2 (distancia de grafo exactamente 2 en la capa),
antipoda (dirección opuesta, misma capa), espejo
(reflexión z a -z, misma capa), giro72 (rotación de 72
grados alrededor del eje del vértice (0,1,phi), misma
capa), doble_radio (cociente de radios = 2, misma
dirección), raiz2_radio (cociente = raiz2, misma
dirección), misma_direccion (misma dirección, distinta
capa). Plantillas de frase declaradas por relación.
Alcance: parejas verdaderas totales de todas las
relaciones = frases deducibles de la receta; combinaciones
por byte declaradas en el informe.

## Brazos

- receta: artefacto de bytes que viajan = receta geométrica
  compacta (base 640, cociente raiz2, 4 capas, frecuencia
  geodésica 3, icosaedro, códigos de relación, espejo y
  giro72: 20 bytes declarados). Regenera coordenadas 3D y
  genera/juzga frases selladas nunca enumeradas; genera
  también la melodía.
- aprendiz: vive solo frases base (arista en un sentido,
  raiz2_radio misma dirección, antipoda/espejo/giro72 solo
  en la capa externa, dentro del centro a una referencia) y
  deduce las selladas por álgebra de relaciones declarada
  (simetría, transitividad de capa, composición
  raiz2*raiz2=doble_radio, arista+arista=salto2, transporte
  radial de antipoda/espejo/giro72 a capas internas).
  Bytes que viajan: grafo aprendido compacto declarado en
  el informe (2 bytes por frase vivida). Sin gradiente;
  experiencia contada.
- controles: control_revuelto (misma receta y bytes,
  palabras permutadas entre nodos: la geometría apunta a
  palabras equivocadas), tabla memorizada de frases vividas
  exactas, constante (acepta siempre y no genera).

Tareas selladas idénticas entre brazos por semilla,
balanceadas por relación para que dentro/misma_capa no
dominen: generación 350 (50 por relación sellada: dada
palabra y relación, producir palabra objetivo de una
pareja sellada nunca vivida ni enumerada en la receta) y
juicio 700 (350 frases selladas verdaderas balanceadas +
350 con una violación), retenido_ood media de generación y
juicio. metrica_secundaria: rechazo fuera de mundo, 100
frases con palabra desconocida o que afirman un nodo en el
polo exacto (dirección inexistente en la geodésica);
umbral de métrica secundaria declarado en la cláusula 3.
Presupuesto de bytes a igual coste: la receta declara 20
bytes y el revuelto los mismos 20; el aprendiz declara su
grafo compacto y la tabla sus frases exactas, contados con
la misma fórmula en el informe. Música: órbita giro72 con
descenso/ascenso radial entre capas y cadencia al centro,
longitud a grado pentatónico, capa a octava, bajo alberti
desde la capa; MIDI formato 1 y MP3 piano sintetizado
verificados (notas reparseadas, duración, en escala).

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula, medias
de 10 semillas:
1. receta y aprendiz: retenido_ood >= 90% (generación y
   juicio por separado >= 85%).
2. control_revuelto, tabla y constante <= 65% de
   retenido_ood; I de la receta > 0.
3. rechazo fuera de mundo >= 95% en receta y aprendiz.
4. las relaciones selladas deducidas no aparecen entre las
   frases vividas ni enumeradas en la receta (verificado
   por construcción: 0 solapes).
5. música: MIDI válido reparseado con >= 200 notas, 100%
   en escala, MP3 generado con duración >= 30 segundos.
PARCIAL si solo la receta cruza la cláusula 1. NEGATIVO en
otro caso. Determinismo repetido cifras idénticas salvo
cpu_seconds. Veredicto honesto (veredicto). Riesgos: la
receta geométrica, las plantillas y el álgebra se dan
(forma dada); las palabras se atan por nosotros y su
significado no aporta; mundo miniatura de 369 nodos, no
español abierto ni LLM real; la escala musical pentatónica
se da, el gusto no se mide. Siguiente pieza sin encolar:
descubrir la receta 3D desde frases vividas sin darla, si
la cadena elige.

# Lateral puente geometria: palabras desde la lapida (2026-12-29)

Antonio el 2026-12-29 10:04 CET: «Hazlo ahora partiendo de
geometria». En el puente anterior la estructura, las
categorias y las frases las cree yo; aqui la estructura y
las relaciones salen de la geometria medida de la lapida
templaria (lateral-frases-lapida-20261229): centro, dos
cadenas de radios entre raiz de 2 (240 y 205, tres niveles),
cuadrado inscrito en el circulo de radio 120 girado 45
grados, estrella de 12 puntos cada 30 grados que une cada
quinto, hueco al sur y primer punto al norte. Las palabras
espanolas se atan a nodos de esa geometria; las frases se
generan desde las relaciones geometricas calculadas de las
coordenadas (dentro, comparten radio, vecino, salto de
estrella, opuesto, doble salto, doble radio), no desde
categorias semanticas inventadas. Definicion operativa:
**I = (retenido_ood% - control_revuelto%) / bytes que viajan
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

24 nodos con coordenadas calculadas de la receta: centro
(0,0); cadena A al norte radios 240, 240/raiz2, 120,
120/raiz2; cadena B al este radios 205, 205/raiz2,
205/2, 205/(2 raiz2); cuadrado de radio 120 con vertices a
45, 135, 225 y 315 grados; estrella de radio 240 con 11
puntos cada 30 grados desde el norte y hueco al sur (270
grados, sin nodo). 24 palabras espanolas se atan a los
nodos con permutacion por semilla (lexico compartido, se
reporta aparte y no entra en I; la permutacion evita que el
significado de la palabra ayude). Relaciones calculadas de
las coordenadas, no listadas a mano por pareja: dentro
(radio menor), comparten_radio (|diferencia de radio| < 1),
vecino (mismo radio y 30 grados), salto (mismo radio y
+150 grados, cada quinto), opuesto (mismo radio y 180
grados), doble_salto (+300 grados), doble_radio (cociente
de radios = 2). Plantillas de frase declaradas por relacion.

## Brazos

- receta: artefacto de bytes que viajan = receta geometrica
  compacta (centro, bases 240 y 205, cociente raiz2 y
  niveles, cuadrado 45 grados, estrella 12 paso 5 hueco
  sur: 12 bytes declarados). Regenera coordenadas y
  genera/juzga frases selladas nunca enumeradas.
- aprendiz: vive solo frases base (dentro entre niveles
  vecinos, comparten_radio eslabones, vecino y salto en un
  sentido, opuesto en un sentido, doble_radio eslabones
  raiz2) y deduce las selladas por algebra de relaciones
  declarada (transitividad, simetria, composicion
  salto+salto=doble_salto, raiz2*raiz2=doble_radio). Bytes
  que viajan: grafo aprendido compacto declarado en el
  informe. Sin gradiente; experiencia contada.
- controles: control_revuelto (misma receta y bytes,
  palabras permutadas entre nodos: la geometria apunta a
  palabras equivocadas), tabla memorizada de frases vividas
  exactas, constante (acepta siempre y genera la palabra
  mas frecuente).

Tareas selladas identicas entre brazos por semilla:
generacion 300 (dada palabra y relacion, producir palabra
objetivo de una pareja sellada nunca vivida ni enumerada en
la receta) y juicio 600 (300 frases selladas verdaderas +
300 con una violacion), retenido_ood media de generacion y
juicio. metrica_secundaria: rechazo del hueco sur y fuera
de mundo, 100 frases que afirman un punto al sur o usan
palabra desconocida; umbral de metrica secundaria declarado
en la clausula 3. Presupuesto de bytes a igual coste: la
receta declara 12 bytes y el revuelto los mismos 12; el
aprendiz declara su grafo compacto y la tabla sus frases
exactas, contados con la misma formula en el informe.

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
PARCIAL si solo la receta cruza la clausula 1. NEGATIVO en
otro caso. Determinismo repetido cifras identicas salvo
cpu_seconds. Veredicto honesto (veredicto). Riesgos: la
receta geometrica y las plantillas se dan (forma dada); las
palabras se atan por nosotros y su significado no aporta;
mundo miniatura de 24 nodos, no espanol abierto ni LLM
real; el aprendiz usa algebra de relaciones declarada, no
descubre la forma; la geometria de la lapida es la medida
de la reconstruccion del libro, no prueba historica.
Siguiente pieza sin encolar: descubrir la receta desde
frases vividas sin darla, si la cadena elige.

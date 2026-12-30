# Lateral lenguaje integrado real (2026-12-30)

Antonio siguiente, objetivo WSP-Lang+MCP 1.0: alimentar el
motor integrado positivo con codigos desde frases reales,
no con vector sonda de prototipo declarado. Pregunta: el
codigo atado viviendo frases reales en espanol, comprimido,
basta en una sola pasada para agrupar palabras, descubrir
primitiva y ley, anotar hechos/excepciones vividos y
componer respuestas selladas nunca vividas, contando bytes
enteros? Definicion operativa:
**I = (profundidad3% - control_revuelto profundidad3%)
/ bytes enteros que viajan x 1000**.
Retorno y correccion: si una clausula no cruza, volver al
ultimo positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas,
determinismo repetido. Parada declarada: no se ajustan
semillas, corpus, mundo, tasas, brazos ni umbrales tras ver
resultados; veredicto honesto. Riesgos declarados abajo.

## Mundo y motor unico (declarado antes)

Corpus: las mismas frases reales en espanol de los
INFORME.md de laterales 2026-12-26..29 de la pieza de
codigos (945 frases, deduplicadas, palabras funcionales
fuera, acentos plegados). Por semilla: 80% frases de vida,
20% selladas nunca vividas. Vocabulario: palabras con
frecuencia >= 8 en la vida (media previa 131,5). Codigo:
PPMI ventana +-4 + SVD 16 dimensiones solo desde frases
de vida, como la pieza positiva; ningun prototipo por
clase entra en el codigo.

Verdad oculta declarada: el codigo verdadero de cada
palabra es su grupo entre 12 al agrupar el codigo real
sin comprimir (k-means determinista). La ley de relacion
vivida despues depende de ese grupo verdadero:
y = (xa + 2*xb + 2*z + 6*I(xa mod 3 == xb mod 3) +
excepcion) mod 12, z en {0,1}, excepciones 1,5% de pares.
Hecho arbitrario p(a) por palabra, sin ley. Vida de
relacion: 800 frases «a con b en z da y»; hechos vividos
del 75% del vocabulario, resto nunca vivido.

Motor en una pasada, sin piezas separadas al responder:
1. Comprime el codigo real pq4x16 libro int4 (indices
   2 B/palabra + libro 128 B + escala 16 B); decodifica.
2. Agrupa lo decodificado en 12 grupos; el grupo es el
   codigo sustituto. Pureza contra el grupo verdadero.
3. Descubre asignacion grupo->valor y coeficientes que
   mas vida de relacion explican, primitiva de igualdad
   modulo 3 en la familia buscada declarada.
4. Anota solo excepciones vividas y hechos vividos en
   tabla minima; ante hecho no anotado se abstiene.
5. Corriente sellada mezclada en una pasada: palabra
   enmascarada entre 8 candidatas de frecuencia parecida
   (ventana +-15 rangos, correccion de la pieza codigos)
   en frases reales selladas, nivel 1, composicion
   profundidad 2 = R(p(a),b,z) y profundidad 3 =
   R(p(p(a)),b,z) nunca vividas, re-pregunta de
   excepciones y hechos vividos, hechos nunca vividos
   (correcto: abstenerse). retenido_ood sellado e
   identico entre brazos por semilla: 200 enmascaradas,
   1000 por nivel/composicion.

Brazos: (B) motor integrado completo alimentado real;
(D) control_revuelto: mismos bytes enteros, indices de
codigo y de grupo permutados entre palabras y valores de
hechos/excepciones permutados; frecuencia: candidata o
clase/hecho mas frecuente de la vida, sin codigo ni ley;
constante: primera candidata / clase fija 0. controles
todos declarados. Presupuesto de bytes a igual coste,
bytes enteros de B: indices 2 B/palabra + libro 128 +
escala 16 + centros de grupo 12x16 a 4 bits = 96 +
asignacion y ley 16 + tabla de excepciones 3 B/entrada +
tabla de hechos (mapa 12 B + 1 B/hecho); D mismos bytes;
frecuencia y constante declaran los suyos.
metrica_secundaria: pureza de grupo, primitiva exacta por
semilla, I y alcance/byte; umbral de metrica secundaria
declarado en la clausula 1. Umbral_numerico en cada
clausula de la puerta.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas:
1. codigo real comprimido: enmascarada sellada >= 35%,
   pureza de grupo >= 65% y coste efectivo <= 4,5
   B/palabra contando libro y escala.
2. ley en una pasada: B retenido_ood nivel 1 >= 55%.
3. hechos y excepciones: hechos vividos >= 95%,
   excepciones re-preguntadas >= 90%, rechazo/abstencion
   ante hechos nunca vividos >= 95%.
4. composicion abierta: B profundidad 2 >= 50% y
   profundidad 3 >= 45%, nunca vividas.
5. control_revuelto, frecuencia y constante <= 20% en
   profundidad 3 y en enmascarada <= 22%, e I >= 40 con
   bytes enteros.
PARCIAL si cruzan 1, 3 y 5. NEGATIVO en otro caso.
Determinismo repetido cifras identicas salvo cpu_seconds.
Veredicto honesto (veredicto). Riesgos: la ley de relacion
depende del grupo del codigo real sin comprimir, forma
declarada: se prueba si el codigo real comprimido
conserva el vecindario que la ley necesita, no que el
espanol abierto tenga esa ley; corpus real pero pequeno
y tecnico; familia de ley/primitiva buscada declarada;
hecho tipo capital sin contexto; palabra nueva sin vida
no tiene codigo y se rechaza. Siguiente pieza sin
encolar: corpus mayor y mas abierto.

Sin commit ni push por el agente lateral; nada encolado
a la cadena; la cadena elige.

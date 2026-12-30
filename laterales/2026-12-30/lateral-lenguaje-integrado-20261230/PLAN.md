# Lateral lenguaje abierto integrado (2026-12-30)

Antonio el 2026-12-30 09:55 CET lanza la puerta integrada
de lenguaje abierto, todo con MCP. Las piezas salieron
positivas sueltas: codigos comprimidos 3,10 B/palabra con
41,85% sellado, primitivas descubiertas 98,5%, ley mas
hechos 98,21% absteniendose ante lo nuevo. Nunca han
funcionado montadas en un solo motor. Pregunta: en una
sola pasada sobre frases selladas, el codigo comprimido
alimenta la primitiva descubierta y la tabla minima de
hechos y excepciones, con los bytes enteros contados?
Definicion operativa:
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
semillas, mundo, tasas, brazos ni umbrales tras ver
resultados; veredicto honesto. Riesgos declarados abajo.

## Mundo y motor unico (declarado antes)

96 palabras espanolas; cada una con codigo oculto 0..11
(8 por codigo, permutado por semilla, significado no
ayuda) y vector sonda de 16 dimensiones = prototipo
aleatorio de su codigo + ruido propio 0,25 por dimension
(forma declarada: la sonda ata el codigo, no frases
reales en esta pieza). Ley oculta con primitiva fuera de
la gramatica lineal: y = (xa + 2*xb + 2*z +
6*I(xa mod 3 == xb mod 3) + excepcion) mod 12, z en
{0,1}, excepciones 1,5% de pares con delta fijo. Hecho
arbitrario p(a) por entidad, sin ley que lo deduzca.
Vida: vectores sonda de las 96 palabras, 800 frases de
relacion «a con b en z da y», hechos de 72 entidades
(24 nunca vividos).

Motor en una pasada, sin piezas separadas al responder:
1. Comprime los vectores pq4x16 libro int4 como la pieza
   anterior: indices 2 B/palabra + libro compartido
   128 B + 16 B de escala; decodifica con el libro
   cuantizado.
2. Agrupa los vectores decodificados en 12 grupos
   (k-means determinista); el grupo es el codigo
   sustituto de cada palabra.
3. Descubre la asignacion grupo->valor 0..11 y los
   coeficientes que mas frases vividas explican, con la
   primitiva de igualdad de clase modulo 3 en la familia
   buscada declarada; la particion modulo 3 resultante
   es la primitiva descubierta, nadie la nombra.
4. Anota solo excepciones vividas (residuo no nulo) y
   solo hechos vividos en tabla minima; ante hecho no
   anotado se abstiene.
5. Responde la corriente sellada mezclada en una pasada:
   nivel 1, composicion profundidad 2 = R(p(a),b,z) y
   profundidad 3 = R(p(p(a)),b,z) nunca vividas,
   re-pregunta de excepciones y hechos vividos, y hechos
   nunca vividos (correcto: abstenerse). retenido_ood
   sellado e identico entre brazos por semilla: 1000
   preguntas por nivel y composicion.

Brazos: (B) motor integrado completo; (D)
control_revuelto: mismos bytes enteros, indices de codigo
permutados entre palabras y valores de hechos y
excepciones permutados; frecuencia: clase mas frecuente
de la vida en relacion y hecho mas frecuente, sin codigo
ni ley; constante: clase fija 0. controles todos
declarados. Presupuesto de bytes a igual coste, bytes
enteros de B: indices 192 + libro 128 + escala 16 +
centros de grupo 12x16 a 4 bits = 96 + asignacion y ley
16 + tabla de excepciones vividas 3 B/entrada + tabla de
hechos (mapa 12 B + 1 B/hecho); D mismos bytes;
frecuencia y constante declaran los suyos.
metrica_secundaria: pureza de grupo (palabra en grupo
cuya mayoria verdadera es su codigo), primitiva exacta
por semilla, I y alcance/byte; umbral de metrica
secundaria declarado en la clausula 1. Umbral_numerico
en cada clausula de la puerta.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas:
1. codigos comprimidos: pureza de grupo >= 95% y coste
   de codigo efectivo <= 4,5 B/palabra contando libro y
   escala; primitiva modulo 3 exacta salvo renombrar en
   >= 80% de semillas.
2. ley en una pasada: B retenido_ood nivel 1 >= 95%.
3. hechos y excepciones: hechos vividos >= 95%,
   excepciones re-preguntadas >= 90%, rechazo/abstencion
   ante hechos nunca vividos >= 95%.
4. composicion abierta: B profundidad 2 >= 90% y
   profundidad 3 >= 85%, nunca vividas.
5. control_revuelto, frecuencia y constante <= 20% en
   profundidad 3, e I >= 100 con bytes enteros.
PARCIAL si cruzan 2, 4 y 5. NEGATIVO en otro caso.
Determinismo repetido cifras identicas salvo cpu_seconds.
Veredicto honesto (veredicto). Riesgos: vector sonda con
prototipo por codigo declarado, no codigo atado desde
frases reales (esa pieza ya salio positiva suelta; aqui
se prueba el montaje); familia de ley y de primitiva
buscadas declaradas, se descubre la asignacion y la
particion, no que existen particiones; mundo cerrado de
96 palabras, no espanol abierto; hecho tipo capital sin
contexto. Siguiente pieza sin encolar: codigos desde
frases reales alimentando este mismo motor.

Sin commit ni push por el agente lateral; nada encolado
a la cadena; la cadena elige.

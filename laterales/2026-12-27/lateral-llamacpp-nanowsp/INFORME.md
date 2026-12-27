# Aplicar llama.cpp a nanoWSP y trazar el proceso

Lateral fuera de la cadena, 2026-12-27. Orden de Antonio: «Aplica
llama.cpp a nanowsp y tracea el proceso». Cadena y ronda 187 intactas,
sin commit ni push, repo weights intacto, nada encolado. Puerta
declarada antes de medir en `PLAN.md` y validada con el MCP real por
stdio, `validate_plan kind='lateral'`: 17/17, sin faltantes
(`mcp_validate.json`). No se ejecutó código de terceros: el clon
llama.cpp de ayer (MIT, `9835ebd`) fue solo referencia de forma; el
bloque es código propio en este scratch (`experiment.py`,
`results.json`).

## Veredicto en una frase

**POSITIVO en la puerta declarada (6/6 cláusulas), con la lectura
honesta de que la forma reproduce el símbolo pero no lo mejora.** El
bloque estilo llama.cpp con pesos escritos por fórmula desde lo
elaborado viviendo acierta **99,8%** en held-out OOD, idéntico cifra a
cifra al símbolo desnudo de ayer (99,8%, 113 B), viajando en **121 B**
de descripción. El símbolo vive en dos sitios medibles: los códigos
del embedding (nacimiento) y la tabla código×código compilada en el
MLP (madurez). Atención y residual lo transportan; RoPE y RMS norm
son fontanería. Materializar la forma cuesta **1.578 B** de pesos
dispersos: el cauce es barato de describir y caro de desplegar.

Símil simple, como le gusta a Antonio: llama.cpp es el cauce del río
ya excavado. Ayer elaboramos el agua viviendo —qué símbolos son el
mismo, qué clase da cada pareja de códigos— y hoy la hemos vertido
en el cauce sin entrenar nada. El río llega al mismo sitio que el
sendero desnudo de ayer, ni un metro más lejos: el cauce no crea el
agua. Lo que sí hace es decirnos, etapa a etapa, dónde va el agua y
dónde solo hay piedras.

## Qué se construyó

Mismo mundo que la elaboración de ayer, para contraste directo: 48
símbolos, valor oculto Z12, 4 alias por valor, clase
`(v(x)+v(y)) mod 12` sin dar la ley, vida 1.200 experiencias con
ruido 5%, held-out OOD 576 parejas nunca vividas, 20 semillas, azar
8,3%.

Forma dada (escrita por fórmula, declarada en el plan): secuencia
`[x, y, QUERY]`, embedding + marcadores de posición/tipo, RMS norm,
atención causal de 2 cabezas con RoPE sobre Q/K y máscara, residual,
MLP SwiGLU (gate/up SiLU/down), norma final, logits y sampler softmax
que decide tarde. La cabeza 1 atiende a `x` y la 2 a `y`; `Wo`
deposita cada código en su ranura del residual de QUERY; cada unidad
oculta del MLP es un AND suave de una pareja de códigos que escribe
su clase en los logits. Los pesos Q/K precompensan RoPE para las
posiciones fijas 0, 1, 2, como haría un peso aprendido para ese
molde.

Contenido descubierto viviendo (no dado): la agrupación en códigos
por intercambiabilidad —número de códigos no dado, media 12,05— y la
tabla código×código por mayoría de la vida. Solo eso se compila a
pesos: fila de embedding = one-hot del código descubierto; unidad
MLP (i,j) → clase de la tabla descubierta. No se dio la ley, ni la
operación Z12, ni los alias. Los valores ocultos solo evalúan las
sondas de etapa.

## La traza, etapa a etapa, con cifras

Ejemplo held-out de la semilla 0: `x=47, y=7`, códigos descubiertos
7 y 6, clase verdadera 9. Y sondas en media de 20 semillas sobre las
576 parejas held-out:

| etapa | qué pasa | cifra |
|---|---|---|
| tokenización/embedding (nacimiento) | cada símbolo se anota como one-hot de su código elaborado; los alias caen en la misma fila | vecino alias más cercano por coseno en embedding **99,9%**; pureza de código **100%** |
| RMS norm + RoPE | reescala y rota Q/K según posición; forma pura | sin RMS, accuracy idéntica 99,8%; sin RoPE cae a 8,7% porque los pesos Q/K están precompensados para RoPE — acoplamiento forma-pesos, no símbolo en RoPE |
| atención (crecimiento) | cabeza 1 mira a `x`, cabeza 2 a `y`; la duda se anota como pesos, no se decide | peso al token correcto **0,902** por cabeza (ejemplo: 0,902/0,090/0,009); entropía 0,352 |
| residual | las ranuras A/B guardan los dos códigos sin borrar el marcador; anotación que se suma | ranura A decodifica código de `x` **100%**, ranura B el de `y` **100%** (ejemplo: 7 con 0,902 y 6 con 0,902) |
| MLP SwiGLU (madurez) | expandir-filtrar-comprimir: la unidad (7,6) se enciende y escribe la clase 9 | unidad dominante = pareja correcta **100%** (ejemplo: (7,6)=1,131 frente a 0,015 la siguiente) |
| logits + sampler | la distribución se colapsa tarde a una clase | margen de logits **9,79**; probabilidad a la clase correcta **0,9975**; entropía 0,0064 (ejemplo: logit 9,95, prob. 0,9994, predicción 9) |

Nacimiento, crecimiento y madurez, en el idioma de Antonio: el
símbolo **nace** en el embedding, cuando lo intercambiable en
contexto recibe el mismo código (99,9% de vecinos alias); **crece**
en atención y residual, donde los dos códigos viajan juntos anotando
duda —0,902 de peso, no 1,0: el contexto contamina un 9% y aun así
las ranuras decodifican al 100%—; **madura** en el MLP, donde la
pareja de códigos compone y escribe la clase, y el sampler decide
tarde con la duda ya casi resuelta (entropía 0,0064).

## Resultados y puerta

Media de 20 semillas, held-out OOD 576 parejas:

| brazo | accuracy | dolores/100 | bytes |
|---|---|---|---|
| **bloque_llama** | **99,81%** (mín 98,09%) | 0,19 | 121 viajando; 1.578 materializados |
| B3 desnudo (ayer, mismo contenido) | 99,81% | 0,19 | 113 |
| A tabla concreta | 7,68% | 92,32 | 1.740 |
| constante | 7,68% | 92,32 | — |
| revuelto (vida barajada) | 7,77% | 92,23 | — |
| pesos aleatorios, misma forma | 8,77% | 91,23 | — |
| pieza apagada | = A cifra a cifra 20/20 | | |
| sin atención | 8,06% | | |
| sin MLP | 8,11% | | |
| sin código en embedding | 8,06% | | |
| atención uniforme (QK=0) | 95,33% | | |
| sin RoPE | 8,71% | | |
| sin RMS norm | 99,81% | | |

Puerta: las 6 cláusulas cruzan — accuracy ≥90%; a 0 puntos de B3 y
+92 sobre la tabla; bytes viajando 121 ≤ 1,25×113 y materializados
1.578 ≤ 4096, dolores 0,19 ≤ 10; sondas de etapa ≥90% todas
(atención 0,902, la más justa); controles ≤25% y pieza apagada
exacta; ablaciones sin atención/MLP/código caen a ~8%. **POSITIVO
literal.**

Dos ablaciones enseñan más que la puerta. **Atención uniforme aún da
95,3%**: sin enrutar, ambas ranuras reciben la mezcla de los dos
códigos y el MLP identifica la pareja sin orden — y como la clase de
este mundo es simétrica, (i,j) y (j,i) escriben lo mismo. La
atención enruta, pero en un mundo simétrico el orden no carga
símbolo; en lenguaje, donde el orden importa, esa ablación debería
caer, y eso es medible. **Sin RoPE cae a 8,7%** no porque RoPE lleve
significado, sino porque nuestros pesos Q/K lo presuponen: forma y
pesos vienen acoplados, igual que en un GGUF real. Reescribir Q/K sin
precompensación recuperaría la accuracy sin RoPE; no se hizo porque
la puerta no lo pedía y no se ajusta tras medir.

## Comparación con lo medido ayer

- **Elaboración POSITIVO 99,8%/113 B**: el bloque reproduce esa cifra
  exacta, semilla a semilla, por +8 B de descripción de forma. La
  forma de llama.cpp ni compra ni pierde símbolo a igual contenido.
- **Escalera nivel 2 POSITIVO 99,8%/185 B**: nuestro bloque es un
  solo peldaño (nivel 1). La escalera dice que dos niveles elaborados
  componen; el equivalente llama.cpp serían dos bloques apilados, y
  aún no está medido si el segundo bloque hereda el símbolo del
  primero o lo deshace.
- **Compilar forma POSITIVO 42 B, 90% a 200 experiencias**: ojo, es
  otra «forma». Aquella era la ley de composición escrita, y ahorró
  vida (200 frente a 1.200). Esta es la forma arquitectónica genérica
  de llama.cpp, y no ahorra ni una experiencia: seguimos necesitando
  las 1.200 para elaborar códigos y tabla. Compilar el cauce no
  ahorra agua; compilar la ley sí.
- **Capas reales Qwen NEGATIVO (embedding 86,1%, pico capa 11
  90,4%, altas 73,3%)**: nuestro embedding da 99,9% de vecino alias
  porque el código se elaboró para eso en un mundo de alias exactos,
  y nuestra única capa no degrada el símbolo porque el MLP escribe la
  clase directamente. En el modelo real las capas altas se
  especializan en predecir el token concreto y deshacen el alias. La
  traza confirma el mapa de ayer: el símbolo ya viene en el
  diccionario/embedding y en la tabla del MLP; subir capas no es, por
  sí solo, elaborar.

## Qué etapa carga el símbolo

Embedding (códigos) y MLP (tabla de composición): sin cualquiera de
los dos, 8%. Atención y residual transportan y anotan duda: sin
atención, 8%, pero con atención uniforme, 95,3% en este mundo
simétrico. RoPE y RMS norm son fontanería de la forma: acoplados a
los pesos, sin contenido. El sampler decide tarde, como pedía
«anotar la duda», pero aquí la duda llega ya resuelta por el MLP
(entropía 0,0064); en alias parciales con ambigüedad invisible es
donde decidir tarde debería pagar, y no está medido en este bloque.

## Incidente declarado

Primera corrida: el control revuelto descubre más de 16 códigos
(la vida barajada fragmenta los grupos) y desbordó las ranuras de
16 dims (`IndexError`) antes de imprimir ninguna cifra. Se amplió la
capacidad a D=112, ranuras de 48, sin mover la puerta ni ver
resultados. El barajado del control revuelto usa semilla derivada
propia, declarada en el código, no el rng de ayer; el control sigue
siendo vida con clases barajadas y cae a 7,77%, cerca del azar.

## Límites honestos

Un bloque, dos cabezas, secuencia de 3 tokens y mundo de alias
exactos: no es escala LLM ni lenguaje. El MLP es en parte un lookup
disfrazado —una unidad por pareja de códigos—, y la traza lo dice en
vez de esconderlo: eso es lo que la tabla código×código es cuando se
viste de transformer. La forma factorizada código-pareja y el sesgo
de intercambiabilidad son estructura dada, como ayer. Los bytes
materializados cuentan solo valores dispersos int8, cota inferior
sin índices; un GGUF denso costaría más. Nada de esto demuestra que
la forma compre generalización: demuestra que puede ejecutar, sin
entrenar, un símbolo elaborado viviendo, y localiza dónde vive.

## Siguiente pieza propuesta, con puerta, nada encolado

Dos bloques apilados estilo llama.cpp para el nivel 2 de la escalera:
el primer bloque elabora códigos de pareja y el segundo compone
parejas de parejas, pesos por fórmula desde lo elaborado en cada
nivel. Puerta: mundo escalera de ayer, held-out nivel 2 ≥90%, bytes
viajando ≤1,25×185 B, sondas por bloque (vecino alias, ranuras,
unidad dominante ≥90%), controles constante/revuelto/pesos
aleatorios ≤25%, pieza apagada = tabla, y ablación de orden
(atención uniforme) en una variante asimétrica del mundo donde
(i,j) ≠ (j,i), para medir si el enrutado carga símbolo cuando el
orden importa. La cadena elige; nada encolado.

## MCP

Uso real por stdio antes de medir: `validate_plan kind='lateral'`
sobre `PLAN.md`, 17/17 presente, válido. Incidente de uso: en la
primera invocación, enviar todas las peticiones por stdin y cerrar
hizo que el servidor respondiera solo a `initialize` y se cerrara
antes de contestar `validate_plan`; mantener stdin abierto hasta
recibir la respuesta con id lo resolvió (`mcp_validate.py`). Lo que
el uso revela y la propuesta de mejora están en `MCP-PROPUESTA.md`;
servidor del repo no tocado.

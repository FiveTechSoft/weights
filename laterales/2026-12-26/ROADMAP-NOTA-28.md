<!-- NOTA §28 ACTUALIZADA 2026-12-26 noche, preparada para push de
     preservación ordenado por Antonio («No se vaya a perder nada, haz
     comit y push cuanto antes»). NO aplicada aún al roadmap.md del
     árbol: la ronda 187 lo ocupa. Aplicar trasplantando sobre el main
     de entonces (remoto verificado 1309f7f6, PR #154), como sección
     nueva tras §27, sin revertir tests/test_wsplang_model_fails.py ni
     tocar .github/workflows/*. Evidencia completa de cada lateral en
     laterales/2026-12-26/<lateral>/ (PLAN, INFORME, experiment.py,
     results.json, MCP-PROPUESTA). -->

## 28. De lo concreto a lo simbólico: elaboración en capas (2026-12-26)

Pregunta de Antonio el 2026-12-26, en sus palabras: «La elaboracion de
lo observado hasta el pensamiento simbolico seria aplicable a wsplang?
Las capas del llm de lo concreto a lo simbolico», «Anota en el
roadmap y lanzalo», «Debemos estar cerca», «no te detengas, lanza
agentes… ya casi tenemos todos los ingredientes» y «adelante con las
tres». Marco que la trajo, solo como marco: en Martorell, ante un
tronco con marcas como ojos, Antonio dijo «Parecen ojos en el árbol,
el ojo es la conciencia», tras ver la Torre de les Hores de Francesc
Pujols y su escala de la vida. Correspondencia con un LLM: abajo lo
concreto (token, presencia), en medio relaciones, arriba lo simbólico
(intención, analogía). Todas las laterales de este día corrieron
fuera de la cadena, puerta declarada antes de medir y validada con el
MCP `validate_plan kind='lateral'` 17/17, ronda 187 intacta, nada
encolado; la cadena elige.

**Dónde estábamos.** El organismo semilla observa, interactúa y anota
sin trampas (primer peldaño). Lo simbólico lo poníamos nosotros:
fase 8 (2026-12-25) exacta y 100 % OOD solo con la representación que
ya contenía la ley; transpilador a pesos PARCIAL (especificación
compila 100 % held-out, store/MLP memorizan). Faltaba elaborar el
símbolo viviendo.

**Looped Weight-Space Programming** (hilo de Heakl traído por Antonio,
«Revisalo a Fondo»). Revisión profunda POSITIVO en puerta / PARCIAL en
verificación completa: arXiv:2612.41432, código MIT; reproducción
propia 100 % en laberintos 15–121, controles 0 %, mezcla aleatoria
alpha 0,0001 → 0 % (pico estrecho); Maze-Hard/Sudoku/Hanoi/GraphWalks
de los autores sin verificar, algoritmo conocido de antemano. Lateral
looped en organismo PARCIAL en puerta literal / mecanismo POSITIVO:
composición OOD L16–256 exacta, supervivencia 100 % cero dolores,
160 B constantes, frente a sufijo-3 90–93 % y dolores ~6; la ley va
escrita, no aprendida. Parche MCP verificado en copia (perfiles
opt-in de `validate_plan`: externo/formula/entrenamiento/comparacion/
edicion, 36 comprobaciones; `wsp_stats('*')` error limpio; 39 tests +
5 subtests en la copia completa), listo para aplicar al cerrar 187.

**Elaboración simbólica POSITIVO 9/9.** Mundo 48 símbolos, valor
oculto Z12, 4 alias/valor, clase (v(x)+v(y)) mod 12 sin dar la ley,
1200 experiencias ruido 5 %, held-out 576 parejas nunca vividas, 20
semillas. Símbolo aprendido agrupando lo intercambiable en contexto:
99,8 % (mín. 98,1 %), 113 B, 0,19 dolores/100, igualando estructura
dada 99,9 %/112 B; tabla concreta 7,7 %/1740 B; relación 70,1 %
pagando la tabla. Descubrió 12 códigos en 19/20 sin dar el número.
Límite: sesgo de intercambiabilidad y forma factorizada dados; alias
exactos, no lenguaje.

**Alias parciales PARCIAL.** Si el contexto se puede ver, degrada con
gracia: símbolo suave con asignación por contexto 96,4 % polisemia,
85,6 % remapeo completo, frente a duro 10,7 % y suave sin contexto
10,8 %; la ablación separa: lo suave solo no salva, el contexto sí.
Si la ambigüedad es invisible colapsa: q=0,10 duro 55,5 %, suave
63,8 %, techo 81,1 %; q=0,25 ambos en el azar con techo 56,8 %.

**Escalera nivel 2 POSITIVO 6/6.** Códigos de códigos: escalera de
dos niveles elaborados viviendo 99,8 % (mín. 98,0 %), 185 B, nivel 1
sin regresión 99,8 %; plano 13,0 %/2957 B; tabla 8,3 %/4215 B;
estructura dada 99,9 %/184 B; ablación sin nivel 1, 18,3 %. Cada
peldaño comprime y generaliza. Límite: forma factorizada dada en
ambos niveles, alias exactos.

**Anotar la duda PARCIAL (5/6).** Inferencia fuerte (distribución,
decidir tarde, reinicios/recocido, selección solo por vida) compra a
igual vida donde colapsábamos: a 1200 experiencias Q10 63,8→77,0 %
(techo 81,1 %, mín. 75,5 % frente a 20,2 %), Q25 del azar a 44,8 %,
C2 remapeo 98,9 % (mín. 90,5 %) a igual bytes. La vida también
compra (base a 4800 ya a ~1 punto del techo), por eso falla una
cláusula: a vida larga no queda nada que comprar. En C2 la inferencia
compra lo que ni 19200 experiencias con base logran (91,1 %).

**Especificación parcial de diccionario NEGATIVO 3/9.** Escribir los
códigos de la mitad no ahorra vida (ambos cruzan 90 % a 1200
experiencias; el cuello es la tabla código×código, 144 celdas) y lo
mal escrito envenena (63,2 %). Compilar lo sabido solo paga si lo
sabido es la parte cara de elaborar.

**llama.cpp PARCIAL.** Revisado el fuente (MIT, solo lectura): se ve
entero el camino de cómputo (tokenización, embedding, RoPE, atención,
residual, MLP, logits, muestreo que decide tarde, bucle que relee su
salida), no el de significado: el código es el cauce/forma, los pesos
el agua/contenido; mismo camino para pesos entrenados o aleatorios.
Compilar la forma es lo que trae escrito; el símbolo elaborado solo
puede estar en los pesos.

**Compilar la forma POSITIVO 10/10.** Escrita solo la operación de
composición, sin valores, y elaborados viviendo los valores: cruza
90 % a 200 experiencias frente a 1200 elaborando todo (1/6 de vida),
42 B frente a 113 B; cada experiencia es una ecuación que constriñe
todos los valores. Desconfianza graduada evita el envenenamiento:
forma errónea a ciegas 26,7 %, con desconfianza 91,8 % (+1 B).
Límite: inferencia de valores con óptimos locales (mín. 43,8 % a vida
sobrada); forma exacta de un nivel, en lenguaje será parcial con
excepciones.

**Capas reales Qwen2.5-0.5B NEGATIVO 4/6.** Alias por sinonimia
humana sin circularidad: embedding ya recupera el alias 86,1 %,
pico capas medias 90,4 % (capa 11), capas altas 73,3 %, última
57,8 %; pesos aleatorios 9,0 %. El símbolo no nace subiendo capas:
ya viene en el diccionario y las capas medias; la cima se especializa
en el siguiente token concreto. El peldaño a imitar es el medio.

**Elaboración en la semilla NEGATIVO.** Base 186 reproducida cifra a
cifra (60 semillas). Capa de códigos latentes anotando la duda sobre
lado×clase: deriva larga heredero dolores 9,92→9,50 cobrando
supervivencia 80,0→76,7 % y comidas; ablaciones fuerzan dolores a
3,85 desplomando supervivencia a 28,3 %. Mecanismo: mira la misma
evidencia que las cuentas de la base ya elaboraron en 50 rondas; en
mundos de alias la elaboración creaba información nueva, aquí solo
reprecia el trueque dolores/supervivencia. No llevar esta capa a la
cadena.

**Lectura del día.** Ingredientes medidos: símbolo elaborado
viviendo, escalera, contexto que desambigua, anotar la duda,
compilar la forma con desconfianza. Lo que falta no es ingrediente
suelto: es elaboración que cree información nueva dentro del
organismo de la cadena (contextos más largos que lado×clase, símbolos
del almacén agrupados por intercambiabilidad, o usar la duda para
escribir/olvidar cuentas en vez de vetar acciones), cada una con su
puerta y la entera como no-regresión. Nada encolado; la cadena elige.

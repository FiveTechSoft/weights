# Lateral aplicar llama.cpp a nanoWSP y trazar el proceso (2026-12-27), puerta antes de medir

Orden de Antonio 2026-12-27 05:47 CET: «Aplica llama.cpp a nanowsp y tracea
el proceso». Fuera de la cadena, sin tocar la cadena ni la ronda 187, sin
commit ni push (sin_push), nada encolado, repo weights intacto (árbol
ocupado por la ronda 187). MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio validate_plan
kind='lateral' antes de medir; propuesta de mejora en MCP-PROPUESTA.md si
el uso revela algo. Checkpoint: results.json. No se ejecuta código de
terceros: el clon llama.cpp de lateral-llamacpp-camino (MIT, commit
9835ebd) es solo lectura de referencia de forma; el bloque es código
propio en este scratch. data/nanowsp_key.npz intacto y sin versionar.

Hereda: lateral-llamacpp-camino PARCIAL (el código de llama.cpp es
forma/cauce: tokenización, embedding, RoPE, RMS norm, atención
QKV/máscara/KV, residual, MLP SiLU, logits, sampler, detokenización,
reintroducción; el significado vive en los pesos); elaboración
simbólica POSITIVO 9/9 (99,8% held-out, 113 B, símbolo aprendido
viviendo iguala estructura dada 99,9%/112 B, tabla 7,7%/1740 B);
escalera nivel 2 POSITIVO 6/6 (99,8%, 185 B); compilar forma POSITIVO
10/10 (90% a 200 experiencias frente a 1200, 42 B); capas reales
Qwen2.5-0.5B NEGATIVO 4/6 (alias embedding 86,1%, pico capa 11 90,4%,
altas 73,3%: el símbolo ya viene en el diccionario).

## Pregunta

Si la forma de llama.cpp se escribe en miniatura y los pesos se
rellenan por fórmula con lo que el organismo elabora viviendo (sin
entrenamiento clásico), ¿el bloque ejecuta la tarea nanoWSP, dónde
nace/crece/madura el símbolo en la traza etapa a etapa, y la forma
compra algo sobre la elaboración desnuda a igual presupuesto?

## Mundo (mismo que elaboración, para contraste directo)

48 símbolos superficiales, valor oculto en Z12, 4 alias por valor,
clase (v(x)+v(y)) mod 12, ley no dada al aprendiz. Held-out retenido
OOD: 576 parejas nunca vividas (25%); vida 1200 experiencias sobre el
resto con ruido 5%; evaluación limpia; 20 semillas, misma generación
que lateral-elaboracion-simbolica. Azar 8,3%. Comidas/dolores por 100
encuentros held-out (acierto = comida, fallo = dolor).

## Qué es forma dada y qué es contenido descubierto (sin trampas)

Forma dada (escrita por fórmula, declarada): la arquitectura estilo
llama.cpp en miniatura — embedding, RoPE sobre Q/K, RMS norm, atención
causal de 2 cabezas con máscara y KV, residual, MLP SwiGLU
(gate/up SiLU/down), norma final, logits, sampler softmax que decide
tarde — y el sesgo genérico ya declarado ayer «lo intercambiable en
contexto es lo mismo» con forma factorizada código-pareja. Secuencia:
[x, y, QUERY]; la cabeza 1 atiende a x y la 2 a y por marcadores de
posición/tipo (forma), Wo deposita cada código en su ranura del
residual de QUERY, y cada unidad oculta del MLP es un AND suave
(SiLU) de una pareja de códigos que escribe su clase en los logits.

Contenido descubierto viviendo (no dado): la agrupación de símbolos
en códigos por intercambiabilidad (número de códigos no dado) y la
tabla código x código -> clase por mayoría de la vida. Eso, y solo
eso, se compila a pesos: fila de embedding = one-hot del código
descubierto; unidad MLP (i,j) -> clase de la tabla descubierta. No se
da la ley, ni Z12 como operación, ni los alias, ni los valores. Los
valores ocultos solo se usan para evaluar sondas de etapa, nunca para
construir pesos.

Bytes que viajan: descripción que regenera el bloque = cabecera 16 B
+ forma declarada 8 B + código por símbolo 48x4 bits + tabla de
códigos n^2x4 bits. Se declara además el coste materializado: pesos
dispersos no nulos contados de las matrices reales (solo valores
int8, cota inferior sin índices), porque la forma de llama.cpp al
materializarse cuesta más que la descripción, como en el
transpilador a pesos (descripción 24 bits, materializado 2376 B).

## Brazos de comparación

- bloque_llama: candidato, forma llama.cpp + contenido elaborado.
- B3_desnudo: símbolo elaborado sin forma transformer (lookup directo
  código x código de ayer, misma vida); ancla a igual contenido.
- A_tabla: base concreta pareja -> clase, nunca vivida -> mayoría.
- constante: control constante, clase mayoritaria de la vida.
- revuelto: control revuelto/shuffled, bloque compilado desde vida
  con clases barajadas; debe caer cerca del azar.
- pesos_aleatorios: misma forma y dispersión, contenido aleatorio
  (códigos permutados al azar y tabla permutada); misma forma, agua
  distinta: debe caer cerca del azar.
- pieza_apagada: bloque apagado = A_tabla cifra a cifra 20/20.
- Ablaciones de etapa (qué etapa carga el símbolo): sin_atencion
  (Wo=0), sin_mlp (down=0), sin_codigo_embedding (one-hot a cero),
  atencion_uniforme (QK=0), sin_rope, sin_rms. Cada una sobre el
  mismo bloque y la misma vida.

## Traza y sondas de etapa (medidas, no descritas)

Por etapa, en held-out: nacimiento = vecino alias más cercano por
coseno en embedding (¿es alias verdadero?) y pureza de código;
crecimiento = peso de atención sobre el token correcto por cabeza,
entropía de atención, decodificación de ranuras del residual
(argmax ranura A = código de x, ranura B = código de y); madurez =
unidad MLP dominante = pareja de códigos correcta, margen de logits,
probabilidad del sampler a la clase correcta y su entropía (duda
anotada hasta decidir tarde). Traza completa de un ejemplo held-out
de la semilla 0 con cifras por etapa en el informe.

## Puerta (umbral numérico, declarada antes de medir, no se mueve)

POSITIVO si todo, en media de 20 semillas:
1. bloque_llama accuracy held-out OOD >= 90%.
2. bloque_llama a <= 1 punto de B3_desnudo (la forma reproduce el
   símbolo elaborado sin perderlo) y supera a A_tabla en >= 30 puntos.
3. Bytes que viajan del bloque <= 4096 y <= 1,25 x bytes de B3_desnudo;
   métrica secundaria con umbral: dolores <= 10 por 100 y pesos
   materializados dispersos <= 4096 B.
4. Sondas de etapa: vecino alias en embedding >= 90%; atención al
   token correcto >= 0,90 por cabeza; ranuras del residual
   decodifican el código correcto >= 90%; unidad MLP dominante =
   pareja correcta >= 90%.
5. Controles: constante <= 25%, revuelto <= 25%, pesos_aleatorios
   <= 25%, pieza_apagada = A cifra a cifra 20/20.
6. Ablaciones que cargan símbolo: sin_atencion, sin_mlp y
   sin_codigo_embedding caen a <= 25% (si alguna no cae, esa etapa
   no carga lo que la traza afirma).
PARCIAL si bloque_llama >= 70% y supera a A en >= 20 puntos pero
falla alguna cláusula de POSITIVO. NEGATIVO en otro caso. Veredicto
honesto según la puerta literal.

Riesgos: que el bloque sea solo un lookup disfrazado de transformer
(es en parte la hipótesis: medir qué etapa carga el símbolo y qué es
fontanería); alias exactos hacen el símbolo descubrible (límite de
ayer, no generaliza a lenguaje); una sola capa y dos cabezas no es
escala LLM; la forma factorizada código-pareja es sesgo dado.
Parada: CPU pequeña, minutos; sin ajuste de umbrales, escalas ni
arquitectura tras ver resultados; incidentes se declaran.

## Límites declarados de antemano

No demuestra lenguaje ni escala; demuestra, si cruza, que la forma de
llama.cpp puede ejecutar un símbolo elaborado viviendo sin
entrenamiento, y localiza en la traza dónde vive ese símbolo.
Comparación con ayer (elaboración 99,8%/113 B, escalera 99,8%/185 B,
compilar forma 42 B, Qwen capas 86,1/90,4/73,3) en el informe.
Siguiente pieza se propone con puerta, nada encolado en la cadena.

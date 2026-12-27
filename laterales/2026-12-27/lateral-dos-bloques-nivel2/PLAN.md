# Lateral dos bloques apilados nivel 2 (2026-12-27), puerta antes de medir

Orden de Antonio 2026-12-27 06:39 CET: «Lanza las tres en paralelo»
(pieza 1 de 3). Fuera de la cadena, sin tocar la cadena ni la ronda 187,
sin commit ni push (sin_push), nada encolado, repo weights intacto.
MCP real del repo (engine/wsplang_mcp_server.py) usado por stdio
validate_plan kind='lateral' antes de medir; propuesta de mejora en
MCP-PROPUESTA.md si el uso revela algo. Checkpoint: results.json.
No se ejecuta código de terceros; bloques código propio en este
scratch. data/nanowsp_key.npz intacto y sin versionar.

Hereda: escalera nivel 2 POSITIVO 6/6 (99,8%/185 B, tabla
8,3%/4215 B, plano código^4 13,0%/2957 B); bloque único estilo
llama.cpp POSITIVO 6/6 hoy (99,81%, 121 B descripción/1578 B
materializado; embedding+MLP cargan el símbolo, atención transporta,
RoPE/RMS fontanería; atención uniforme aún 95,3% porque el mundo de
un nivel era simétrico y el orden no cargaba símbolo).

## Pregunta

¿Dos bloques apilados estilo llama.cpp ejecutan el nivel 2 de la
escalera (códigos de códigos) con el contenido elaborado viviendo, y
en un mundo asimétrico el orden/posición carga símbolo de verdad
(la ablación que el mundo simétrico de hoy no podía hacer)?

## Mundo (mismo que escalera nivel 2, asimétrico en nivel 2)

48 símbolos, valor oculto Z12, 4 alias exactos. Leyes no dadas:
nivel 1 pareja (x,y) -> a=(v(x)+v(y)) mod 12; nivel 2 pareja de
parejas ((x,y),(u,w)) -> (a+2b) mod 12, asimétrica: intercambiar las
parejas cambia la clase salvo a=b. Vida única dos fases, misma
corriente todos los brazos: 1200 experiencias de parejas (75% de
parejas) + 1200 de parejas de parejas (componentes de parejas de
entrenamiento), ruido 5%. Held-out OOD nivel 2: 2000 cuádruplas nunca
vividas, componentes de las 2304 parejas (incluidas 576 nunca vividas
en fase 1), evaluación limpia. Held-out nivel 1: 576 parejas. 20
semillas. Azar 8,3%. Comidas/dolores por 100 encuentros held-out.

## Forma dada vs contenido descubierto (sin trampas)

Forma dada (escrita por fórmula, declarada): secuencia
[x, y, u, w, QUERY] con marcadores de posición; dos bloques estilo
llama.cpp apilados (RMS norm, atención causal 2 cabezas con RoPE,
residual, MLP SwiGLU). Bloque 1: en los tokens y/w, cabeza 1 atiende
al token anterior de la pareja y cabeza 2 a sí mismo; su MLP es AND
suave de la pareja de códigos y escribe la clase de nivel 1 en la
ranura CLASS1 de ese token. Bloque 2: en QUERY, cabeza 1 atiende a y
y cabeza 2 a w; su MLP es AND suave de la pareja de clases y escribe
logits de nivel 2; sampler softmax decide tarde. Sesgos genéricos ya
declarados: intercambiabilidad en contexto y forma factorizada en
ambos niveles. Constantes de escala de la forma fijadas por álgebra
de construcción antes de medir, no ajustadas sobre held-out.

Contenido descubierto viviendo (no dado): códigos por
intercambiabilidad (número no dado), tabla código×código de nivel 1
y tabla clase×clase de nivel 2 por mayoría de la vida. Solo eso se
compila a pesos (embedding one-hot del código; unidades MLP1 según
tabla nivel 1; unidades MLP2 según tabla nivel 2). No se dan leyes,
ni Z12 como operación, ni alias, ni valores. Valores ocultos solo
evalúan sondas.

Bytes que viajan: cabecera 16 B + forma declarada 16 B + código por
símbolo 48×4 bits + tabla nivel 1 n²×4 bits + tabla nivel 2 12²×4
bits. Materializados: pesos dispersos no nulos de las matrices
reales de ambos bloques (valores int8, cota inferior sin índices),
declarados por separado.

## Brazos de comparación

- dos_bloques: candidato.
- C_escalera_desnuda: escalera de ayer, mismo contenido, sin forma
  transformer; ancla a igual contenido.
- A_tabla: tabla concreta nivel 2; B_plano: código^4 plano.
- constante: control constante, clase mayoritaria vida nivel 2.
- revuelto: control revuelto/shuffled, contenido elaborado desde
  vida con clases barajadas en ambas fases.
- pesos_aleatorios: misma forma, códigos y tablas aleatorios.
- pieza_apagada: = A_tabla cifra a cifra 20/20.
- Ablación de orden (mundo asimétrico): orden_intercambiado_verdad_
  original (entrada (q,p), verdad de (p,q): debe caer, el orden
  carga), orden_intercambiado_verdad_intercambiada (debe seguir
  acertando: lee la posición, no memoriza), atencion_uniforme (QK=0
  en ambos bloques: sin posición, debe caer), sin_marcadores.
- Ablaciones por bloque/etapa: sin_bloque1, sin_bloque2, sin_mlp1,
  sin_mlp2, sin_atencion1, sin_atencion2, sin_codigo_embedding,
  sin_rope, sin_rms.

## Sondas de etapa

Bloque 1: atención al token correcto por cabeza en y/w; ranura
CLASS1 en y/w decodifica la clase de nivel 1 correcta; unidad MLP1
dominante = pareja de códigos correcta. Bloque 2: atención de QUERY
a y/w por cabeza; ranuras A2/B2 decodifican a/b; unidad MLP2
dominante = pareja de clases correcta; margen de logits, prob.
sampler a la clase correcta y entropía. Traza de un ejemplo
held-out semilla 0.

## Puerta (umbral numérico, declarada antes de medir, no se mueve)

POSITIVO si todo, media 20 semillas:
1. dos_bloques accuracy held-out OOD nivel 2 >= 90%.
2. dos_bloques a <= 1 punto de C_escalera_desnuda y supera a A_tabla
   y a B_plano en >= 30 puntos.
3. Bytes que viajan <= 4096 y <= 1,25 × bytes de C desnuda; métrica
   secundaria: dolores <= 10/100 y materializados <= 4096 B.
4. Sondas: CLASS1 decodifica >= 90% en y y en w; atención bloque 2
   al token correcto >= 0,80 por cabeza; A2/B2 decodifican >= 90%;
   unidad MLP2 dominante correcta >= 90%.
5. Orden carga símbolo: orden_intercambiado contra verdad original
   <= 25% y contra verdad intercambiada >= 90%; atencion_uniforme
   <= 25%.
6. Controles: constante <= 25%, revuelto <= 25%, pesos_aleatorios
   <= 25%, pieza_apagada = A cifra a cifra 20/20; ablaciones
   sin_bloque1, sin_bloque2, sin_mlp1, sin_mlp2, sin_codigo_embedding
   caen a <= 25%.
PARCIAL si dos_bloques >= 70% y supera a A en >= 20 puntos pero
falla alguna cláusula. NEGATIVO en otro caso.

Riesgos: lookup disfrazado en dos pisos (hipótesis parcial: medir qué
carga cada bloque y si el orden por fin carga); alias exactos; forma
factorizada dada en ambos niveles; dos bloques no son escala LLM.
Parada: CPU pequeña; sin ajuste de umbrales/escalas tras ver
resultados; incidentes se declaran.

## Límites declarados de antemano

No demuestra lenguaje ni escala ni ganancia en la cadena; demuestra,
si cruza, que la forma transformer en dos pisos ejecuta la escalera
elaborada viviendo y que la posición carga símbolo cuando la ley es
asimétrica. Siguiente pieza se propone con puerta, nada encolado.

## Enmienda declarada tras diagnóstico semilla 0 (puerta intacta)

Primer run completo matado por contención CPU con las laterales
paralelas antes de ver cifras. Diagnóstico semilla 0: bloque 1
perfecto (CLASS1 decodifica 100% en y/w) pero su MLP también
disparaba en x/u/QUERY, contaminando el residual de QUERY y dejando
la atención del bloque 2 casi uniforme (0,26). Corrección de forma,
intención ya declarada arriba («en los tokens y/w... escribe»):
dimensiones flag de posición que suprimen MLP1 fuera de y/w y MLP2
fuera de QUERY; constantes de escala recalculadas por álgebra de
normas del residual. Ningún umbral de la puerta se mueve. Forward
implementado con operaciones dispersas exactas (los ceros de las
matrices no aportan); bytes materializados contados de las matrices
densas construidas.
Enmienda 2 (misma diagnóstico, puerta intacta): las flags bajan el
marcador normado a sqrt(2/3) y el sesgo MLP suprimía también el token
correcto en w. Constantes de forma recalculadas por álgebra:
A_QK 3,5->5, sesgo gate 13->11, down1 0,25->0,5, escalas marcador
bloque 2 a los valores normados que salen de las normas del residual
(0,50 símbolo, 0,95 QUERY).
